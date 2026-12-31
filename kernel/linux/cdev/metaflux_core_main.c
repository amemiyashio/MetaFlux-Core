#include <linux/fs.h>
#include <linux/dma-mapping.h>
#include <linux/eventfd.h>
#include <linux/init.h>
#include <linux/jiffies.h>
#include <linux/kref.h>
#include <linux/kernel.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/platform_device.h>
#include <linux/poll.h>
#include <linux/scatterlist.h>
#include <linux/sched/mm.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/vmalloc.h>
#include <linux/wait.h>

#include <metaflux/contracts/shared/device.h>
#include <metaflux/contracts/driver/linux/transport.h>

#define MF_CDEV_RING_CAPACITY UINT32_C(256)
#define MF_CDEV_SUBMISSION_QUEUE_ID UINT64_C(1)
#define MF_CDEV_COMPLETION_QUEUE_ID UINT64_C(2)
#define MF_CDEV_GENERATION UINT64_C(1)
#define MF_CDEV_DAEMON_INCARNATION UINT64_C(1)
#define MF_CDEV_VIEW_SERIAL UINT64_C(1)

#define MF_CDEV_RAW_SINGLE_MAPPING_SIZE                                               \
	(sizeof(mf_ring_header_v1) +                                                   \
	 (sizeof(mf_ring_descriptor_v1) * (size_t)MF_CDEV_RING_CAPACITY))
#define MF_CDEV_SINGLE_MAPPING_SIZE PAGE_ALIGN(MF_CDEV_RAW_SINGLE_MAPPING_SIZE)
#define MF_CDEV_MAPPING_SIZE (MF_CDEV_SINGLE_MAPPING_SIZE * (size_t)2)
#define MF_CDEV_PAYLOAD_PGOFF_V0 2UL
#define MF_CDEV_PAYLOAD_MAX_SIZE (UINT64_C(67108864))
#define MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS 4U
#define MF_CDEV_REGISTERED_MEMORY_MAX_BYTES \
	(MF_CDEV_PAYLOAD_MAX_SIZE * (u64)MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS)
#define MF_CDEV_REGISTERED_MEMORY_FIRST_HANDLE UINT64_C(3)

struct mf_cdev_file {
	bool control;
	bool negotiated;
	bool queue_created;
	bool lease;
	bool memory_allocated;
	bool memory_registered;
	u64 negotiated_features;
	struct eventfd_ctx *submission_eventfd;
	struct eventfd_ctx *completion_eventfd;
};

struct mf_cdev_queue {
	void *mapping;
	size_t allocation_size;
	u64 mapping_size;
	struct mf_registry_view_id_v1 view_id;
	u64 generation;
	struct mf_cdev_file *queue_owner;
	struct mf_cdev_file *lease_owner;
	struct mf_cdev_file *eventfd_owner;
	struct eventfd_ctx *submission_eventfd;
	struct eventfd_ctx *completion_eventfd;
	struct kref refs;
	atomic_t vma_refs;
	bool root_ref_held;
	bool online;
	wait_queue_head_t wait;
};

struct mf_cdev_memory {
	void *mapping;
	size_t allocation_size;
	u64 byte_count;
	u64 handle;
	u64 generation;
	struct mf_cdev_file *owner;
	struct kref refs;
	atomic_t vma_refs;
	bool root_ref_held;
	bool owner_ref_held;
	bool online;
};

struct mf_cdev_registered_memory {
	struct page **pages;
	unsigned long page_count;
	struct sg_table sg_table;
	struct device *dma_device;
	enum dma_data_direction dma_direction;
	int dma_nents;
	struct mm_struct *mm;
	u64 user_address;
	u64 byte_count;
	u64 handle;
	u64 generation;
	u32 flags;
	struct mf_cdev_file *owner;
	bool online;
};

#include "mf_cdev_generation.h"

static DEFINE_MUTEX(mf_cdev_lock);
static struct mf_cdev_queue mf_cdev_queue;
static struct mf_cdev_memory mf_cdev_payload;
static struct mf_cdev_registered_memory
	mf_cdev_registered[MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS];
static struct platform_device *mf_cdev_dma_provider;
static u64 mf_cdev_dma_mask;
static u32 mf_cdev_dma_width;
static struct miscdevice mf_cdev_data_device;

static void mf_cdev_queue_release(struct kref *reference)
{
	struct mf_cdev_queue *queue = container_of(reference, struct mf_cdev_queue, refs);

	if (queue->mapping != NULL) {
		vfree(queue->mapping);
		queue->mapping = NULL;
		queue->allocation_size = 0;
	}
}

static void mf_cdev_payload_release(struct kref *reference)
{
	struct mf_cdev_memory *memory = container_of(reference, struct mf_cdev_memory, refs);

	if (memory->mapping != NULL) {
		vfree(memory->mapping);
		memory->mapping = NULL;
		memory->allocation_size = 0;
		memory->byte_count = 0;
		memory->handle = 0;
		memory->generation = 0;
	}
}

static bool mf_cdev_bytes_zero(const u8 *bytes, size_t count)
{
	size_t index;

	for (index = 0; index < count; ++index) {
		if (bytes[index] != 0U)
			return false;
	}
	return true;
}

static enum dma_data_direction mf_cdev_dma_direction(u32 flags)
{
	const bool device_reads = (flags & MF_UAPI_MEMORY_REGISTER_FLAG_READ_V0) != 0U;
	const bool device_writes = (flags & MF_UAPI_MEMORY_REGISTER_FLAG_WRITE_V0) != 0U;

	if (device_reads && device_writes)
		return DMA_BIDIRECTIONAL;
	return device_reads ? DMA_TO_DEVICE : DMA_FROM_DEVICE;
}

static bool mf_cdev_dma_mapping_available(struct device *device)
{
	return device != NULL && device->dma_mask != NULL && *device->dma_mask != 0U;
}

static struct device *mf_cdev_dma_device(void)
{
	if (mf_cdev_dma_provider == NULL)
		return NULL;
	return &mf_cdev_dma_provider->dev;
}

static int mf_cdev_dma_provider_register(void)
{
	struct device *device;
	int result;

	mf_cdev_dma_provider = platform_device_alloc("metaflux-dma", -1);
	if (mf_cdev_dma_provider == NULL)
		return -ENOMEM;
	device = &mf_cdev_dma_provider->dev;
	mf_cdev_dma_mask = DMA_BIT_MASK(64);
	device->dma_mask = &mf_cdev_dma_mask;
	device->coherent_dma_mask = DMA_BIT_MASK(64);
	result = dma_set_mask_and_coherent(device, DMA_BIT_MASK(64));
	if (result != 0)
		result = dma_set_mask_and_coherent(device, DMA_BIT_MASK(32));
	if (result != 0 || !mf_cdev_dma_mapping_available(device)) {
		platform_device_put(mf_cdev_dma_provider);
		mf_cdev_dma_provider = NULL;
		return result != 0 ? result : -EOPNOTSUPP;
	}
	mf_cdev_dma_width = fls64(*device->dma_mask);
	if (mf_cdev_dma_width == 0U) {
		platform_device_put(mf_cdev_dma_provider);
		mf_cdev_dma_provider = NULL;
		return -EOPNOTSUPP;
	}
	result = platform_device_add(mf_cdev_dma_provider);
	if (result != 0) {
		platform_device_put(mf_cdev_dma_provider);
		mf_cdev_dma_provider = NULL;
		mf_cdev_dma_width = 0U;
		return result;
	}
	return 0;
}

static void mf_cdev_dma_provider_unregister(void)
{
	if (mf_cdev_dma_provider != NULL) {
		platform_device_unregister(mf_cdev_dma_provider);
		mf_cdev_dma_provider = NULL;
	}
	mf_cdev_dma_width = 0U;
}

static void mf_cdev_init_ring(struct mf_ring_header_v1 *header, u64 queue_id)
{
	mf_ring_descriptor_v1 *descriptors;
	u32 index;

	memset(header, 0, sizeof(*header));
	header->metadata.magic = MF_SHARED_RING_MAGIC;
	header->metadata.abi_version = MF_SHARED_DEVICE_ABI_VERSION_1;
	header->metadata.header_size = sizeof(*header);
	header->metadata.descriptor_size = sizeof(mf_ring_descriptor_v1);
	header->metadata.capacity = MF_CDEV_RING_CAPACITY;
	header->metadata.mapping_size = MF_CDEV_SINGLE_MAPPING_SIZE;
	header->metadata.registry_view_id = mf_cdev_queue.view_id;
	header->metadata.queue_id = queue_id;
	header->metadata.queue_generation = mf_cdev_queue.generation;

	descriptors = (mf_ring_descriptor_v1 *)((u8 *)header + sizeof(*header));
	for (index = 0; index < MF_CDEV_RING_CAPACITY; ++index)
		WRITE_ONCE(descriptors[index].sequence, index);
}

static int mf_cdev_validate_size(u32 struct_size, size_t expected)
{
	return struct_size == expected ? 0 : -EINVAL;
}

static int mf_cdev_eventfd_get(s32 descriptor, struct eventfd_ctx **out_context)
{
	struct eventfd_ctx *context;

	if (out_context == NULL)
		return -EINVAL;
	*out_context = NULL;
	if (descriptor < 0)
		return 0;
	context = eventfd_ctx_fdget(descriptor);
	if (IS_ERR(context))
		return PTR_ERR(context);
	*out_context = context;
	return 0;
}

static void mf_cdev_eventfd_put(struct eventfd_ctx **context)
{
	if (context != NULL && *context != NULL) {
		eventfd_ctx_put(*context);
		*context = NULL;
	}
}

static void mf_cdev_payload_mark_offline_locked(void)
{
	if (mf_cdev_payload.online) {
		mf_cdev_payload.online = false;
		if (mf_cdev_payload.root_ref_held) {
			mf_cdev_payload.root_ref_held = false;
			kref_put(&mf_cdev_payload.refs, mf_cdev_payload_release);
		}
	}
}

static void mf_cdev_queue_mark_offline_locked(void)
{
	if (mf_cdev_queue.online) {
		mf_cdev_queue.online = false;
		wake_up_all(&mf_cdev_queue.wait);
		if (mf_cdev_queue.root_ref_held) {
			mf_cdev_queue.root_ref_held = false;
			kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
		}
	}
}

static void mf_cdev_registered_resources_release(struct page **pages, unsigned long page_count,
							 struct sg_table *sg_table,
							 struct device *dma_device,
							 enum dma_data_direction dma_direction,
							 int dma_nents, struct mm_struct *mm, u32 flags)
{
	if (dma_device != NULL && sg_table != NULL && sg_table->sgl != NULL && dma_nents > 0)
		dma_unmap_sg(dma_device, sg_table->sgl, sg_table->orig_nents, dma_direction);
	if (sg_table != NULL && sg_table->sgl != NULL)
		sg_free_table(sg_table);
	if (pages != NULL) {
		if ((flags & MF_UAPI_MEMORY_REGISTER_FLAG_WRITE_V0) != 0U)
			unpin_user_pages_dirty_lock(pages, page_count, true);
		else
			unpin_user_pages(pages, page_count);
	}
	if (mm != NULL) {
		(void)account_locked_vm(mm, page_count, false);
		mmput(mm);
	}
	kvfree(pages);
}

static void mf_cdev_registered_memory_destroy(struct mf_cdev_registered_memory *memory)
{
	if (memory == NULL)
		return;
	mf_cdev_registered_resources_release(memory->pages, memory->page_count,
						     &memory->sg_table, memory->dma_device,
						     memory->dma_direction, memory->dma_nents,
						     memory->mm, memory->flags);
	memset(memory, 0, sizeof(*memory));
}

static bool mf_cdev_registered_memory_take_locked(struct mf_cdev_file *owner, u64 handle,
							  struct mf_cdev_registered_memory *out_memory)
{
	unsigned int index;

	if (out_memory == NULL)
		return false;
	for (index = 0; index < MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS; ++index) {
		struct mf_cdev_registered_memory *memory = &mf_cdev_registered[index];

		if (!memory->online || (owner != NULL && memory->owner != owner) ||
		    (handle != 0U && memory->handle != handle))
			continue;
		*out_memory = *memory;
		memset(memory, 0, sizeof(*memory));
		return true;
	}
	return false;
}

static bool mf_cdev_registered_memory_has_owner_locked(const struct mf_cdev_file *owner)
{
	unsigned int index;

	for (index = 0; index < MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS; ++index) {
		if (mf_cdev_registered[index].online && mf_cdev_registered[index].owner == owner)
			return true;
	}
	return false;
}

static bool mf_cdev_registered_memory_handle_exists_locked(u64 handle)
{
	unsigned int index;

	for (index = 0; index < MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS; ++index) {
		if (mf_cdev_registered[index].online && mf_cdev_registered[index].handle == handle)
			return true;
	}
	return false;
}

static int mf_cdev_memory_alloc(struct mf_cdev_file *file, void __user *argument)
{
	mf_uapi_memory_v0 request;
	void *mapping;
	size_t allocation_size;
	int result;
	bool operation_ref = false;

	if (file == NULL || file->control)
		return -EPERM;
	if (copy_from_user(&request, argument, sizeof(request)) != 0)
		return -EFAULT;
	if (mf_cdev_validate_size(request.struct_size, sizeof(request)) != 0 || request.flags != 0U ||
	    request.handle != 0U || request.byte_count == 0U ||
	    request.byte_count > MF_CDEV_PAYLOAD_MAX_SIZE || request.alignment < PAGE_SIZE ||
	    (request.alignment & (request.alignment - 1U)) != 0U || request.offset != 0U ||
	    request.fd != -1 || !mf_cdev_bytes_zero(request.reserved, sizeof(request.reserved)))
		return -EINVAL;

	allocation_size = PAGE_ALIGN((size_t)request.byte_count);
	if (allocation_size < request.byte_count || allocation_size == 0U)
		return -EOVERFLOW;
	mapping = vmalloc_user(allocation_size);
	if (mapping == NULL)
		return -ENOMEM;

	mutex_lock(&mf_cdev_lock);
	if (!file->negotiated) {
		mutex_unlock(&mf_cdev_lock);
		vfree(mapping);
		return -EPERM;
	}
	if (!mf_cdev_queue.online) {
		mutex_unlock(&mf_cdev_lock);
		vfree(mapping);
		return -ENODEV;
	}
	if (request.generation != 0U && mf_cdev_generation_is_stale(request.generation, mf_cdev_queue.generation)) {
		mutex_unlock(&mf_cdev_lock);
		vfree(mapping);
		return -EINVAL;
	}
	if (mf_cdev_payload.online || mf_cdev_payload.mapping != NULL) {
		mutex_unlock(&mf_cdev_lock);
		vfree(mapping);
		return -EBUSY;
	}
	mf_cdev_payload.mapping = mapping;
	mf_cdev_payload.allocation_size = allocation_size;
	mf_cdev_payload.byte_count = allocation_size;
	mf_cdev_payload.handle = MF_CDEV_SUBMISSION_QUEUE_ID;
	mf_cdev_payload.generation = mf_cdev_queue.generation;
	mf_cdev_payload.owner = file;
	kref_init(&mf_cdev_payload.refs);
	mf_cdev_payload.root_ref_held = true;
	kref_get(&mf_cdev_payload.refs);
	mf_cdev_payload.owner_ref_held = true;
	kref_get(&mf_cdev_payload.refs);
	operation_ref = true;
	atomic_set(&mf_cdev_payload.vma_refs, 0);
	mf_cdev_payload.online = true;
	file->memory_allocated = true;
	request.handle = mf_cdev_payload.handle;
	request.generation = mf_cdev_payload.generation;
	request.byte_count = mf_cdev_payload.byte_count;
	request.alignment = max_t(u64, request.alignment, PAGE_SIZE);
	request.offset = (u64)MF_CDEV_PAYLOAD_PGOFF_V0 * (u64)PAGE_SIZE;
	request.fd = -1;
	mutex_unlock(&mf_cdev_lock);

	result = copy_to_user(argument, &request, sizeof(request));
	if (result != 0) {
		mutex_lock(&mf_cdev_lock);
		if (mf_cdev_payload.owner == file) {
			mf_cdev_payload.owner = NULL;
			file->memory_allocated = false;
			mf_cdev_payload_mark_offline_locked();
			if (mf_cdev_payload.owner_ref_held) {
				mf_cdev_payload.owner_ref_held = false;
				kref_put(&mf_cdev_payload.refs, mf_cdev_payload_release);
			}
		}
		if (operation_ref) {
			operation_ref = false;
			kref_put(&mf_cdev_payload.refs, mf_cdev_payload_release);
		}
		mutex_unlock(&mf_cdev_lock);
		return -EFAULT;
	}
	mutex_lock(&mf_cdev_lock);
	operation_ref = false;
	kref_put(&mf_cdev_payload.refs, mf_cdev_payload_release);
	mutex_unlock(&mf_cdev_lock);
	return 0;
}

static int mf_cdev_memory_query(struct mf_cdev_file *file, void __user *argument)
{
	mf_uapi_memory_v0 request;

	if (file == NULL || !file->control)
		return -EPERM;
	if (copy_from_user(&request, argument, sizeof(request)) != 0)
		return -EFAULT;
	if (mf_cdev_validate_size(request.struct_size, sizeof(request)) != 0 ||
	    request.flags != 0U || request.handle != 0U || request.generation != 0U ||
	    request.byte_count != 0U || request.alignment != 0U || request.offset != 0U ||
	    request.fd != -1 || !mf_cdev_bytes_zero(request.reserved, sizeof(request.reserved)))
		return -EINVAL;

	mutex_lock(&mf_cdev_lock);
	if (!file->lease || !file->negotiated) {
		mutex_unlock(&mf_cdev_lock);
		return -EPERM;
	}
	if (!mf_cdev_queue.online) {
		mutex_unlock(&mf_cdev_lock);
		return -ENODEV;
	}
	if (!mf_cdev_payload.online || mf_cdev_payload.mapping == NULL ||
	    mf_cdev_payload.owner == NULL ||
	    mf_cdev_generation_is_stale(mf_cdev_payload.generation, mf_cdev_queue.generation)) {
		mutex_unlock(&mf_cdev_lock);
		return -EAGAIN;
	}
	request.handle = mf_cdev_payload.handle;
	request.generation = mf_cdev_payload.generation;
	request.byte_count = mf_cdev_payload.byte_count;
	request.alignment = PAGE_SIZE;
	request.offset = (u64)MF_CDEV_PAYLOAD_PGOFF_V0 * (u64)PAGE_SIZE;
	request.fd = -1;
	mutex_unlock(&mf_cdev_lock);

	return copy_to_user(argument, &request, sizeof(request)) == 0 ? 0 : -EFAULT;
}

static int mf_cdev_memory_register(struct mf_cdev_file *file, void __user *argument)
{
	mf_uapi_memory_v0 request;
	struct mf_cdev_registered_memory retired;
	struct page **pages = NULL;
	struct sg_table sg_table;
	struct mm_struct *mm = NULL;
	struct device *dma_device = NULL;
	enum dma_data_direction dma_direction = DMA_NONE;
	int dma_nents = 0;
	unsigned long start;
	unsigned long end;
	unsigned long first;
	unsigned long last;
	unsigned long page_count;
	unsigned int gup_flags;
	long pinned;
	int result;
	bool reap_registered = false;
	unsigned int slot_index = MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS;
	u64 registered_handle = 0U;

	memset(&sg_table, 0, sizeof(sg_table));
	memset(&retired, 0, sizeof(retired));
	if (file == NULL || file->control)
		return -EPERM;
	if (copy_from_user(&request, argument, sizeof(request)) != 0)
		return -EFAULT;
	if (mf_cdev_validate_size(request.struct_size, sizeof(request)) != 0 ||
		!mf_cdev_bytes_zero(request.reserved, sizeof(request.reserved)))
		return -EINVAL;

	if (request.handle != 0U) {
		if (request.flags != 0U || request.generation == 0U || request.byte_count != 0U ||
		    request.alignment != 0U || request.offset != 0U || request.fd != -1)
			return -EINVAL;
		mutex_lock(&mf_cdev_lock);
		if (mf_cdev_generation_is_stale(request.generation, mf_cdev_queue.generation)) {
			mutex_unlock(&mf_cdev_lock);
			return -EINVAL;
		}
		if (!mf_cdev_registered_memory_handle_exists_locked(request.handle)) {
			mutex_unlock(&mf_cdev_lock);
			return -ENOENT;
		}
		if (!mf_cdev_registered_memory_take_locked(file, request.handle, &retired)) {

			mutex_unlock(&mf_cdev_lock);
			return -EPERM;
		}
		reap_registered = true;
		file->memory_registered = mf_cdev_registered_memory_has_owner_locked(file);
		mutex_unlock(&mf_cdev_lock);
		if (reap_registered)
			mf_cdev_registered_memory_destroy(&retired);
		memset(&request, 0, sizeof(request));
		request.struct_size = sizeof(request);
		request.fd = -1;
		return copy_to_user(argument, &request, sizeof(request)) == 0 ? 0 : -EFAULT;
	}

	if ((request.flags & ~MF_UAPI_MEMORY_REGISTER_KNOWN_FLAGS_V0) != 0U ||
	    (request.flags & (MF_UAPI_MEMORY_REGISTER_FLAG_READ_V0 |
                       MF_UAPI_MEMORY_REGISTER_FLAG_WRITE_V0)) == 0U ||
	    request.byte_count == 0U || request.byte_count > MF_CDEV_PAYLOAD_MAX_SIZE ||
	    request.alignment < PAGE_SIZE ||
	    (request.alignment & (request.alignment - 1U)) != 0U || request.offset == 0U ||
	    request.offset > (u64)ULONG_MAX || request.byte_count > (u64)ULONG_MAX || request.fd != -1)
		return -EINVAL;
	if (request.offset > (u64)ULONG_MAX - request.byte_count)
		return -EOVERFLOW;
	if (request.offset + request.byte_count > (u64)ULONG_MAX - (PAGE_SIZE - 1U))
		return -EOVERFLOW;
	dma_device = mf_cdev_dma_device();
	if (!mf_cdev_dma_mapping_available(dma_device))
		return -EOPNOTSUPP;

	start = (unsigned long)request.offset;
	end = start + (unsigned long)request.byte_count;
	first = start & PAGE_MASK;
	last = (end + PAGE_SIZE - 1U) & PAGE_MASK;
	page_count = (last - first) >> PAGE_SHIFT;
	if (page_count == 0U || page_count > INT_MAX ||
	    page_count > SIZE_MAX / sizeof(*pages) || current->mm == NULL)
		return -EINVAL;

	mm = current->mm;
	mmget(mm);
	result = account_locked_vm(mm, page_count, true);
	if (result != 0) {
		mmput(mm);
		return result;
	}
	pages = kvmalloc_array(page_count, sizeof(*pages), GFP_KERNEL);
	if (pages == NULL) {
		(void)account_locked_vm(mm, page_count, false);
		mmput(mm);
		return -ENOMEM;
	}
	/* pin_user_pages_fast() supplies FOLL_PIN; only long-term and write intent are caller flags. */
	gup_flags = FOLL_LONGTERM;
	if ((request.flags & MF_UAPI_MEMORY_REGISTER_FLAG_WRITE_V0) != 0U)
		gup_flags |= FOLL_WRITE;
	pinned = pin_user_pages_fast(first, (int)page_count, gup_flags, pages);
	if (pinned < 0 || pinned != (long)page_count) {
		if (pinned > 0)
			unpin_user_pages(pages, pinned);
		kvfree(pages);
		(void)account_locked_vm(mm, page_count, false);
		mmput(mm);
		return pinned < 0 ? (int)pinned : -EFAULT;
	}
	result = sg_alloc_table_from_pages(&sg_table, pages, (unsigned int)page_count,
					  offset_in_page(start), request.byte_count, GFP_KERNEL);
	if (result != 0) {
		mf_cdev_registered_resources_release(pages, page_count, &sg_table, dma_device,
							     dma_direction, dma_nents, mm, request.flags);
		return result;
	}
	dma_direction = mf_cdev_dma_direction(request.flags);
	dma_nents = dma_map_sg(dma_device, sg_table.sgl, sg_table.orig_nents, dma_direction);
	if (dma_nents <= 0) {
		mf_cdev_registered_resources_release(pages, page_count, &sg_table, dma_device,
							     dma_direction, dma_nents, mm, request.flags);
		return -EIO;
	}

	mutex_lock(&mf_cdev_lock);
	if (!file->negotiated) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_registered_resources_release(pages, page_count, &sg_table, dma_device,
							     dma_direction, dma_nents, mm, request.flags);
		return -EPERM;
	}
	if ((file->negotiated_features & MF_UAPI_FEATURE_REGISTERED_MEMORY_V0) == 0U) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_registered_resources_release(pages, page_count, &sg_table, dma_device,
							     dma_direction, dma_nents, mm, request.flags);
		return -EOPNOTSUPP;
	}
	if (request.generation != 0U && mf_cdev_generation_is_stale(request.generation, mf_cdev_queue.generation)) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_registered_resources_release(pages, page_count, &sg_table, dma_device,
						     dma_direction, dma_nents, mm, request.flags);
		return -EINVAL;
	}
	if (!mf_cdev_queue.online) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_registered_resources_release(pages, page_count, &sg_table, dma_device,
							     dma_direction, dma_nents, mm, request.flags);
		return -ENODEV;
	}
	{
		u64 registered_bytes = 0U;
		unsigned int index;

		for (index = 0; index < MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS; ++index) {
			struct mf_cdev_registered_memory *memory = &mf_cdev_registered[index];

			if (memory->online || memory->pages != NULL) {
				if (registered_bytes > MF_CDEV_REGISTERED_MEMORY_MAX_BYTES ||
				    memory->byte_count > MF_CDEV_REGISTERED_MEMORY_MAX_BYTES - registered_bytes) {
					mutex_unlock(&mf_cdev_lock);
					mf_cdev_registered_resources_release(pages, page_count, &sg_table,
								     dma_device, dma_direction, dma_nents, mm,
								     request.flags);
					return -EBUSY;
				}
				registered_bytes += memory->byte_count;
				continue;
			}
			if (slot_index == MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS)
				slot_index = index;
		}
		if (slot_index == MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS ||
		    request.byte_count > MF_CDEV_REGISTERED_MEMORY_MAX_BYTES - registered_bytes) {
			mutex_unlock(&mf_cdev_lock);
			mf_cdev_registered_resources_release(pages, page_count, &sg_table, dma_device,
							     dma_direction, dma_nents, mm, request.flags);
			return -EBUSY;
		}
	}
	{
		struct mf_cdev_registered_memory *memory = &mf_cdev_registered[slot_index];

		memory->pages = pages;
		memory->page_count = page_count;
		memory->sg_table = sg_table;
		memory->dma_device = dma_device;
		memory->dma_direction = dma_direction;
		memory->dma_nents = dma_nents;
		memory->mm = mm;
		memory->user_address = request.offset;
		memory->byte_count = request.byte_count;
		memory->handle = MF_CDEV_REGISTERED_MEMORY_FIRST_HANDLE + slot_index;
		memory->generation = mf_cdev_queue.generation;
		memory->flags = request.flags;
		memory->owner = file;
		memory->online = true;
		registered_handle = memory->handle;
	}
	file->memory_registered = true;
	request.handle = registered_handle;
	request.generation = mf_cdev_queue.generation;
	request.alignment = PAGE_SIZE;
	request.fd = -1;
	memset(&sg_table, 0, sizeof(sg_table));
	mutex_unlock(&mf_cdev_lock);

	if (copy_to_user(argument, &request, sizeof(request)) != 0) {
		mutex_lock(&mf_cdev_lock);
		reap_registered = mf_cdev_registered_memory_take_locked(file, registered_handle, &retired);
		file->memory_registered = mf_cdev_registered_memory_has_owner_locked(file);
		mutex_unlock(&mf_cdev_lock);
		if (reap_registered)
			mf_cdev_registered_memory_destroy(&retired);
		return -EFAULT;
	}
	return 0;
}

static int mf_cdev_negotiate(struct mf_cdev_file *file, void __user *argument)
{
	mf_uapi_negotiate_v0 request;
	u64 supported = MF_UAPI_FEATURE_QUEUE_MMAP_V0 | MF_UAPI_FEATURE_EVENTFD_V0 |
			MF_UAPI_FEATURE_REGISTERED_MEMORY_V0 | MF_UAPI_FEATURE_WORKER_BROKER_V0;

	if (copy_from_user(&request, argument, sizeof(request)) != 0)
		return -EFAULT;
	if (mf_cdev_validate_size(request.struct_size, sizeof(request)) != 0 || request.flags != 0U ||
	    !mf_cdev_bytes_zero(request.reserved, sizeof(request.reserved)))
		return -EINVAL;
	if (request.version != MF_UAPI_VERSION_V0 || (request.required_features & ~supported) != 0U)
		return -EOPNOTSUPP;

	mutex_lock(&mf_cdev_lock);
	if (!mf_cdev_queue.online) {
		mutex_unlock(&mf_cdev_lock);
		return -ENODEV;
	}
	request.required_features &= supported;
	request.optional_features &= supported;
	request.registry_view_daemon = mf_cdev_queue.view_id.daemon_incarnation;
	request.registry_view_serial = mf_cdev_queue.view_id.view_serial;
	request.device_generation = mf_cdev_queue.generation;
	request.descriptor_size = sizeof(mf_ring_descriptor_v1);
	request.ring_order = ilog2(MF_CDEV_RING_CAPACITY);
	request.max_queues = 1U;
	request.max_regions = MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS;
	request.max_inflight = MF_CDEV_RING_CAPACITY;
	request.dma_width = mf_cdev_dma_width;
	request.dma_alignment = PAGE_SIZE;
	file->negotiated_features = request.required_features | request.optional_features;
	file->negotiated = true;
	mutex_unlock(&mf_cdev_lock);

	return copy_to_user(argument, &request, sizeof(request)) == 0 ? 0 : -EFAULT;
}

static int mf_cdev_queue_create(struct mf_cdev_file *file, void __user *argument)
{
	mf_uapi_queue_v0 request;
	struct eventfd_ctx *submission_eventfd = NULL;
	struct eventfd_ctx *completion_eventfd = NULL;
	s32 submission_descriptor;
	s32 completion_descriptor;
	int result;

	if (copy_from_user(&request, argument, sizeof(request)) != 0)
		return -EFAULT;
	if (mf_cdev_validate_size(request.struct_size, sizeof(request)) != 0 || request.flags != 0U ||
	    request.queue_id != 0U || request.submission_eventfd < -1 ||
	    request.completion_eventfd < -1 ||
	    (request.submission_eventfd < 0) != (request.completion_eventfd < 0) ||
	    !mf_cdev_bytes_zero(request.reserved, sizeof(request.reserved)))
		return -EINVAL;
	submission_descriptor = request.submission_eventfd;
	completion_descriptor = request.completion_eventfd;
	result = mf_cdev_eventfd_get(request.submission_eventfd, &submission_eventfd);
	if (result != 0)
		return result == -EBADF ? -EINVAL : result;
	result = mf_cdev_eventfd_get(request.completion_eventfd, &completion_eventfd);
	if (result != 0) {
		mf_cdev_eventfd_put(&submission_eventfd);
		return result == -EBADF ? -EINVAL : result;
	}

	mutex_lock(&mf_cdev_lock);
	if (!file->negotiated) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&submission_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -EPERM;
	}
	if (file->queue_created) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&submission_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -EBUSY;
	}
	if (!mf_cdev_queue.online) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&submission_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -ENODEV;
	}
	if (mf_cdev_queue.queue_owner != NULL && mf_cdev_queue.queue_owner != file) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&submission_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -EBUSY;
	}
	if (mf_cdev_queue.eventfd_owner != NULL) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&submission_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -EBUSY;
	}
	request.queue_id = MF_CDEV_SUBMISSION_QUEUE_ID;
	request.queue_generation = mf_cdev_queue.generation;
	request.mmap_offset = 0U;
	request.mapping_size = mf_cdev_queue.mapping_size;
	request.capacity = MF_CDEV_RING_CAPACITY;
	request.descriptor_size = sizeof(mf_ring_descriptor_v1);
	request.submission_eventfd = submission_descriptor;
	request.completion_eventfd = completion_descriptor;
	if (submission_eventfd != NULL || completion_eventfd != NULL) {
		mf_cdev_queue.submission_eventfd = submission_eventfd;
		mf_cdev_queue.completion_eventfd = completion_eventfd;
		mf_cdev_queue.eventfd_owner = file;
		file->submission_eventfd = submission_eventfd;
		file->completion_eventfd = completion_eventfd;
	}
	mf_cdev_queue.queue_owner = file;
	kref_get(&mf_cdev_queue.refs);
	file->queue_created = true;
	mutex_unlock(&mf_cdev_lock);

	if (copy_to_user(argument, &request, sizeof(request)) != 0) {
		mutex_lock(&mf_cdev_lock);
		if (mf_cdev_queue.queue_owner == file)
			mf_cdev_queue.queue_owner = NULL;
		if (mf_cdev_queue.eventfd_owner == file) {
			mf_cdev_queue.eventfd_owner = NULL;
			mf_cdev_queue.submission_eventfd = NULL;
			mf_cdev_queue.completion_eventfd = NULL;
			file->submission_eventfd = NULL;
			file->completion_eventfd = NULL;
			mf_cdev_eventfd_put(&submission_eventfd);
			mf_cdev_eventfd_put(&completion_eventfd);
		}
		file->queue_created = false;
		kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
		mutex_unlock(&mf_cdev_lock);
		return -EFAULT;
	}
	return 0;
}

static int mf_cdev_worker_lease(struct mf_cdev_file *file, void __user *argument)
{
	mf_uapi_worker_lease_v0 request;
	struct eventfd_ctx *kick_eventfd = NULL;
	struct eventfd_ctx *completion_eventfd = NULL;
	bool claimed = false;
	int result;

	if (!file->control)
		return -EPERM;
	if (copy_from_user(&request, argument, sizeof(request)) != 0)
		return -EFAULT;
	if (mf_cdev_validate_size(request.struct_size, sizeof(request)) != 0 || request.flags != 0U ||
	    request.kick_eventfd < -1 || request.completion_eventfd < -1 ||
	    (request.kick_eventfd < 0) != (request.completion_eventfd < 0) ||
	    !mf_cdev_bytes_zero(request.reserved, sizeof(request.reserved)))
		return -EINVAL;
	result = mf_cdev_eventfd_get(request.kick_eventfd, &kick_eventfd);
	if (result != 0)
		return result == -EBADF ? -EINVAL : result;
	result = mf_cdev_eventfd_get(request.completion_eventfd, &completion_eventfd);
	if (result != 0) {
		mf_cdev_eventfd_put(&kick_eventfd);
		return result == -EBADF ? -EINVAL : result;
	}

	mutex_lock(&mf_cdev_lock);
	if (file->lease) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&kick_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -EBUSY;
	}
	if (!mf_cdev_queue.online) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&kick_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -ENODEV;
	}
	if (mf_cdev_queue.lease_owner != NULL && mf_cdev_queue.lease_owner != file) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&kick_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -EBUSY;
	}
	if (mf_cdev_queue.eventfd_owner != NULL && mf_cdev_queue.eventfd_owner != file) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&kick_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -EBUSY;
	}
	if ((request.daemon_incarnation != 0U &&
	     request.daemon_incarnation != mf_cdev_queue.view_id.daemon_incarnation) ||
	    (request.registry_view_serial != 0U &&
	     request.registry_view_serial != mf_cdev_queue.view_id.view_serial) ||
	    (request.device_generation != 0U && mf_cdev_generation_is_stale(request.device_generation, mf_cdev_queue.generation))) {
		mutex_unlock(&mf_cdev_lock);
		mf_cdev_eventfd_put(&kick_eventfd);
		mf_cdev_eventfd_put(&completion_eventfd);
		return -ESTALE;
	}
	request.daemon_incarnation = mf_cdev_queue.view_id.daemon_incarnation;
	request.registry_view_serial = mf_cdev_queue.view_id.view_serial;
	request.identity_record_id = MF_KERNEL_PRIMARY_ENTRY_ID;
	request.device_generation = mf_cdev_queue.generation;
	request.lease_id = MF_CDEV_SUBMISSION_QUEUE_ID;
	request.queue_mmap_offset = 0U;
	request.queue_mapping_size = mf_cdev_queue.mapping_size;
	if (kick_eventfd != NULL || completion_eventfd != NULL) {
		mf_cdev_queue.submission_eventfd = kick_eventfd;
		mf_cdev_queue.completion_eventfd = completion_eventfd;
		mf_cdev_queue.eventfd_owner = file;
		file->submission_eventfd = kick_eventfd;
		file->completion_eventfd = completion_eventfd;
	}
	mf_cdev_queue.lease_owner = file;
	kref_get(&mf_cdev_queue.refs);
	file->lease = true;
	claimed = true;
	mutex_unlock(&mf_cdev_lock);

	if (copy_to_user(argument, &request, sizeof(request)) != 0) {
		if (claimed) {
			mutex_lock(&mf_cdev_lock);
			if (mf_cdev_queue.lease_owner == file)
				mf_cdev_queue.lease_owner = NULL;
			if (mf_cdev_queue.eventfd_owner == file) {
				mf_cdev_queue.eventfd_owner = NULL;
				mf_cdev_queue.submission_eventfd = NULL;
				mf_cdev_queue.completion_eventfd = NULL;
				file->submission_eventfd = NULL;
				file->completion_eventfd = NULL;
				mf_cdev_eventfd_put(&kick_eventfd);
				mf_cdev_eventfd_put(&completion_eventfd);
			}
			file->lease = false;
			kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
			mutex_unlock(&mf_cdev_lock);
		}
		return -EFAULT;
	}
	return 0;
}

static long mf_cdev_wait(struct mf_cdev_file *file, void __user *argument)
{
	mf_uapi_wait_v0 request;
	struct mf_ring_header_v1 *completion;
	u64 observed;
	long timeout;
	long result;
	long final_result;
	long remaining;
	bool satisfied = false;

	if (copy_from_user(&request, argument, sizeof(request)) != 0)
		return -EFAULT;
	if (mf_cdev_validate_size(request.struct_size, sizeof(request)) != 0 || request.flags != 0U ||
	    request.queue_id != MF_CDEV_SUBMISSION_QUEUE_ID || request.timeline == 0U ||
	    !mf_cdev_bytes_zero(request.reserved, sizeof(request.reserved)))
		return -EINVAL;

	timeout = request.timeout_ns == ~UINT64_C(0) ? MAX_SCHEDULE_TIMEOUT :
		  (long)nsecs_to_jiffies64(request.timeout_ns);
	if (request.timeout_ns != 0U && timeout == 0)
		timeout = 1;
	if (timeout < 0 || timeout > MAX_SCHEDULE_TIMEOUT)
		timeout = MAX_SCHEDULE_TIMEOUT;
	remaining = timeout;

	mutex_lock(&mf_cdev_lock);
	if (!file->queue_created) {
		mutex_unlock(&mf_cdev_lock);
		return -EPERM;
	}
	if (mf_cdev_queue.mapping == NULL) {
		mutex_unlock(&mf_cdev_lock);
		return -ENODEV;
	}
	kref_get(&mf_cdev_queue.refs);
	completion = (struct mf_ring_header_v1 *)((u8 *)mf_cdev_queue.mapping +
							  MF_CDEV_SINGLE_MAPPING_SIZE);
	mutex_unlock(&mf_cdev_lock);
	/*
	 * Completion producers update the shared mapping from user space, so they
	 * cannot wake this kernel wait queue. Observe that producer with a bounded
	 * sleep while retaining immediate owner-death wakeups.
	 */
	result = 0;
	for (;;) {
		if (!READ_ONCE(mf_cdev_queue.online))
			break;
		if (READ_ONCE(completion->producer.position) >= request.timeline) {
			satisfied = true;
			break;
		}
		if (remaining == 0)
			break;
		result = wait_event_interruptible_timeout(
			mf_cdev_queue.wait,
			(!READ_ONCE(mf_cdev_queue.online) ||
			 READ_ONCE(completion->producer.position) >= request.timeline),
			remaining == MAX_SCHEDULE_TIMEOUT ? 1 : min_t(long, remaining, 1));
		if (result < 0)
			break;
		if (remaining != MAX_SCHEDULE_TIMEOUT && result == 0) {
			if (remaining <= 1)
				remaining = 0;
			else
				--remaining;
		}
	}
	observed = READ_ONCE(completion->producer.position);
	if (!satisfied && READ_ONCE(mf_cdev_queue.online) && observed >= request.timeline)
		satisfied = true;
	request.observed_timeline = observed;
	final_result = 0;
	if (copy_to_user(argument, &request, sizeof(request)) != 0)
		final_result = -EFAULT;
	else if (!READ_ONCE(mf_cdev_queue.online))
		final_result = -ENODEV;
	else if (result < 0)
		final_result = -ERESTARTSYS;
	else if (!satisfied)
		final_result = -ETIMEDOUT;
	mutex_lock(&mf_cdev_lock);
	kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
	mutex_unlock(&mf_cdev_lock);
	return final_result;
}

static long mf_cdev_ioctl(struct file *file_pointer, unsigned int command,
				  unsigned long argument)
{
	struct mf_cdev_file *file = file_pointer->private_data;
	void __user *user_argument = (void __user *)argument;

	if (file == NULL || user_argument == NULL)
		return -EINVAL;
	switch (command) {
	case MF_UAPI_IOCTL_NEGOTIATE:
		return mf_cdev_negotiate(file, user_argument);
	case MF_UAPI_IOCTL_QUEUE_CREATE:
		return mf_cdev_queue_create(file, user_argument);
	case MF_UAPI_IOCTL_WORKER_LEASE:
		return mf_cdev_worker_lease(file, user_argument);
	case MF_UAPI_IOCTL_WAIT:
		return mf_cdev_wait(file, user_argument);
	case MF_UAPI_IOCTL_MEMORY_ALLOC:
		return mf_cdev_memory_alloc(file, user_argument);
	case MF_UAPI_IOCTL_MEMORY_QUERY:
		return mf_cdev_memory_query(file, user_argument);
	case MF_UAPI_IOCTL_MEMORY_REGISTER:
		return mf_cdev_memory_register(file, user_argument);
	default:
		return -ENOTTY;
	}
}

static void mf_cdev_vma_open(struct vm_area_struct *vma)
{
	struct mf_cdev_queue *queue = vma->vm_private_data;

	if (queue != NULL) {
		mutex_lock(&mf_cdev_lock);
		kref_get(&queue->refs);
		atomic_inc(&queue->vma_refs);
		mutex_unlock(&mf_cdev_lock);
	}
}

static void mf_cdev_vma_close(struct vm_area_struct *vma)
{
	struct mf_cdev_queue *queue = vma->vm_private_data;

	if (queue != NULL) {
		mutex_lock(&mf_cdev_lock);
		atomic_dec(&queue->vma_refs);
		kref_put(&queue->refs, mf_cdev_queue_release);
		mutex_unlock(&mf_cdev_lock);
	}
}

static const struct vm_operations_struct mf_cdev_vm_ops = {
	.open = mf_cdev_vma_open,
	.close = mf_cdev_vma_close,
};

static void mf_cdev_memory_vma_open(struct vm_area_struct *vma)
{
	struct mf_cdev_memory *memory = vma->vm_private_data;

	if (memory != NULL) {
		mutex_lock(&mf_cdev_lock);
		kref_get(&memory->refs);
		atomic_inc(&memory->vma_refs);
		mutex_unlock(&mf_cdev_lock);
	}
}

static void mf_cdev_memory_vma_close(struct vm_area_struct *vma)
{
	struct mf_cdev_memory *memory = vma->vm_private_data;

	if (memory != NULL) {
		mutex_lock(&mf_cdev_lock);
		atomic_dec(&memory->vma_refs);
		kref_put(&memory->refs, mf_cdev_payload_release);
		mutex_unlock(&mf_cdev_lock);
	}
}

static const struct vm_operations_struct mf_cdev_memory_vm_ops = {
	.open = mf_cdev_memory_vma_open,
	.close = mf_cdev_memory_vma_close,
};

static int mf_cdev_mmap(struct file *file_pointer, struct vm_area_struct *vma)
{
	struct mf_cdev_file *file = file_pointer->private_data;
	unsigned long length;
	int result;

	if (file == NULL || vma == NULL)
		return -EINVAL;
	length = vma->vm_end - vma->vm_start;
	if (vma->vm_pgoff == MF_CDEV_PAYLOAD_PGOFF_V0) {
		bool worker_lease;
		mutex_lock(&mf_cdev_lock);
		worker_lease = file->control && file->lease;
		if (!mf_cdev_payload.online || mf_cdev_payload.mapping == NULL ||
		    mf_cdev_payload.owner == NULL ||
		    (mf_cdev_payload.owner != file && !worker_lease) ||
		    length != mf_cdev_payload.byte_count) {
			mutex_unlock(&mf_cdev_lock);
			return mf_cdev_payload.online ? -EINVAL : -ENODEV;
		}
		vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP);
		vma->vm_ops = &mf_cdev_memory_vm_ops;
		vma->vm_private_data = &mf_cdev_payload;
		kref_get(&mf_cdev_payload.refs);
		atomic_inc(&mf_cdev_payload.vma_refs);
		result = remap_vmalloc_range(vma, mf_cdev_payload.mapping, 0);
		if (result != 0) {
			atomic_dec(&mf_cdev_payload.vma_refs);
			kref_put(&mf_cdev_payload.refs, mf_cdev_payload_release);
		}
		mutex_unlock(&mf_cdev_lock);
		return result;
	}
	if (vma->vm_pgoff != 0U)
		return -EINVAL;
	mutex_lock(&mf_cdev_lock);
	if ((!file->queue_created && !file->lease) || length != mf_cdev_queue.mapping_size) {
		mutex_unlock(&mf_cdev_lock);
		return -EINVAL;
	}
	if (!mf_cdev_queue.online || mf_cdev_queue.mapping == NULL) {
		mutex_unlock(&mf_cdev_lock);
		return -ENODEV;
	}
	vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP);
	vma->vm_ops = &mf_cdev_vm_ops;
	vma->vm_private_data = &mf_cdev_queue;
	kref_get(&mf_cdev_queue.refs);
	atomic_inc(&mf_cdev_queue.vma_refs);
	result = remap_vmalloc_range(vma, mf_cdev_queue.mapping, 0);
	if (result != 0) {
		atomic_dec(&mf_cdev_queue.vma_refs);
		kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
	}
	mutex_unlock(&mf_cdev_lock);
	return result;
}

static __poll_t mf_cdev_poll(struct file *file_pointer, poll_table *wait)
{
	struct mf_cdev_file *file = file_pointer->private_data;
	struct mf_ring_header_v1 *completion;
	__poll_t mask = 0;

	if (file == NULL)
		return EPOLLERR;
	poll_wait(file_pointer, &mf_cdev_queue.wait, wait);
	mutex_lock(&mf_cdev_lock);
	if (file->control || !file->queue_created || !mf_cdev_queue.online ||
	    mf_cdev_queue.mapping == NULL) {
		mask = EPOLLHUP | EPOLLERR;
	} else {
		kref_get(&mf_cdev_queue.refs);
		completion = (struct mf_ring_header_v1 *)((u8 *)mf_cdev_queue.mapping +
							  MF_CDEV_SINGLE_MAPPING_SIZE);
		if (READ_ONCE(completion->producer.position) !=
		    READ_ONCE(completion->consumer.position))
			mask = EPOLLIN | EPOLLRDNORM;
		kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
	}
	mutex_unlock(&mf_cdev_lock);
	return mask;
}

static int mf_cdev_open_common(struct inode *inode, struct file *file_pointer, bool control)
{
	struct mf_cdev_file *file;

	file = kzalloc(sizeof(*file), GFP_KERNEL);
	if (file == NULL)
		return -ENOMEM;
	file->control = control;
	file_pointer->private_data = file;
	return 0;
}

static int mf_cdev_open_control(struct inode *inode, struct file *file_pointer)
{
	return mf_cdev_open_common(inode, file_pointer, true);
}

static int mf_cdev_open_data(struct inode *inode, struct file *file_pointer)
{
	return mf_cdev_open_common(inode, file_pointer, false);
}

static int mf_cdev_release(struct inode *inode, struct file *file_pointer)
{
	struct mf_cdev_file *file = file_pointer->private_data;
	struct mf_cdev_registered_memory retired[MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS];
	unsigned int retired_count = 0U;

	if (file == NULL)
		return 0;
	memset(retired, 0, sizeof(retired));
	mutex_lock(&mf_cdev_lock);
	/*
	 * Closing a queue owner or worker lease must release ownership without
	 * permanently retiring the static fixture. Only module unload marks the
	 * queue offline; otherwise a later daemon bind cannot renegotiate.
	 */
	if (file->queue_created) {
		if (mf_cdev_queue.queue_owner == file)
			mf_cdev_queue.queue_owner = NULL;
		file->queue_created = false;
		kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
	}
	if (file->lease) {
		if (mf_cdev_queue.lease_owner == file)
			mf_cdev_queue.lease_owner = NULL;
		file->lease = false;
		kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
	}
	if (mf_cdev_queue.eventfd_owner == file) {
		mf_cdev_queue.eventfd_owner = NULL;
		mf_cdev_queue.submission_eventfd = NULL;
		mf_cdev_queue.completion_eventfd = NULL;
		mf_cdev_eventfd_put(&file->submission_eventfd);
		mf_cdev_eventfd_put(&file->completion_eventfd);
	}
	if (mf_cdev_payload.owner == file) {
		mf_cdev_payload.owner = NULL;
		file->memory_allocated = false;
		mf_cdev_payload_mark_offline_locked();
		if (mf_cdev_payload.owner_ref_held) {
			mf_cdev_payload.owner_ref_held = false;
			kref_put(&mf_cdev_payload.refs, mf_cdev_payload_release);
		}
	}
	while (retired_count < MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS &&
	       mf_cdev_registered_memory_take_locked(file, 0U, &retired[retired_count]))
		++retired_count;
	file->memory_registered = false;
	mutex_unlock(&mf_cdev_lock);
	while (retired_count > 0U) {
		--retired_count;
		mf_cdev_registered_memory_destroy(&retired[retired_count]);
	}
	kfree(file);
	return 0;
}

static const struct file_operations mf_cdev_control_fops = {
	.owner = THIS_MODULE,
	.open = mf_cdev_open_control,
	.release = mf_cdev_release,
	.unlocked_ioctl = mf_cdev_ioctl,
	.compat_ioctl = mf_cdev_ioctl,
	.mmap = mf_cdev_mmap,
};

static const struct file_operations mf_cdev_data_fops = {
	.owner = THIS_MODULE,
	.open = mf_cdev_open_data,
	.release = mf_cdev_release,
	.unlocked_ioctl = mf_cdev_ioctl,
	.compat_ioctl = mf_cdev_ioctl,
	.mmap = mf_cdev_mmap,
	.poll = mf_cdev_poll,
};

static struct miscdevice mf_cdev_control_device = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "metafluxctl",
	.fops = &mf_cdev_control_fops,
	.mode = 0600,
};

static struct miscdevice mf_cdev_data_device = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "metaflux0",
	.fops = &mf_cdev_data_fops,
	.mode = 0600,
};

static int __init mf_cdev_init(void)
{
	struct mf_ring_header_v1 *submission;
	struct mf_ring_header_v1 *completion;
	int result;

	memset(&mf_cdev_queue, 0, sizeof(mf_cdev_queue));
	memset(&mf_cdev_payload, 0, sizeof(mf_cdev_payload));
	memset(&mf_cdev_registered, 0, sizeof(mf_cdev_registered));
	mf_cdev_queue.view_id.daemon_incarnation = MF_CDEV_DAEMON_INCARNATION;
	mf_cdev_queue.view_id.view_serial = MF_CDEV_VIEW_SERIAL;
	mf_cdev_queue.generation = MF_CDEV_GENERATION;
	mf_cdev_queue.mapping_size = MF_CDEV_MAPPING_SIZE;
	mf_cdev_queue.allocation_size = PAGE_ALIGN(MF_CDEV_MAPPING_SIZE);
	kref_init(&mf_cdev_queue.refs);
	mf_cdev_queue.root_ref_held = true;
	init_waitqueue_head(&mf_cdev_queue.wait);
	atomic_set(&mf_cdev_queue.vma_refs, 0);
	atomic_set(&mf_cdev_payload.vma_refs, 0);
	mf_cdev_queue.mapping = vmalloc_user(mf_cdev_queue.allocation_size);
	if (mf_cdev_queue.mapping == NULL)
		return -ENOMEM;
	submission = (struct mf_ring_header_v1 *)mf_cdev_queue.mapping;
	completion = (struct mf_ring_header_v1 *)((u8 *)mf_cdev_queue.mapping +
						  MF_CDEV_SINGLE_MAPPING_SIZE);
	mf_cdev_init_ring(submission, MF_CDEV_SUBMISSION_QUEUE_ID);
	mf_cdev_init_ring(completion, MF_CDEV_COMPLETION_QUEUE_ID);
	mf_cdev_queue.online = true;
	result = mf_cdev_dma_provider_register();
	if (result != 0)
		goto fail_mapping;
	mf_cdev_control_device.parent = &mf_cdev_dma_provider->dev;
	mf_cdev_data_device.parent = &mf_cdev_dma_provider->dev;

	result = misc_register(&mf_cdev_control_device);
	if (result != 0)
		goto fail_provider;
	result = misc_register(&mf_cdev_data_device);
	if (result != 0) {
		misc_deregister(&mf_cdev_control_device);
		goto fail_provider;
	}
	pr_info("metaflux_core: cdev queues ready (generation %llu, mapping %llu bytes)\n",
		(unsigned long long)mf_cdev_queue.generation,
		(unsigned long long)mf_cdev_queue.mapping_size);
	return 0;

fail_provider:
	mf_cdev_dma_provider_unregister();
fail_mapping:
	mf_cdev_queue.online = false;
	mf_cdev_queue.root_ref_held = false;
	kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
	return result;
}

static void __exit mf_cdev_exit(void)
{
	struct mf_cdev_registered_memory retired[MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS];
	unsigned int retired_count = 0U;

	memset(retired, 0, sizeof(retired));
	misc_deregister(&mf_cdev_data_device);
	misc_deregister(&mf_cdev_control_device);
	mutex_lock(&mf_cdev_lock);
	mf_cdev_queue_mark_offline_locked();
	if (mf_cdev_queue.queue_owner != NULL) {
		mf_cdev_queue.queue_owner->queue_created = false;
		mf_cdev_queue.queue_owner = NULL;
		kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
	}
	if (mf_cdev_queue.lease_owner != NULL) {
		mf_cdev_queue.lease_owner->lease = false;
		mf_cdev_queue.lease_owner = NULL;
		kref_put(&mf_cdev_queue.refs, mf_cdev_queue_release);
	}
	if (mf_cdev_queue.eventfd_owner != NULL) {
		mf_cdev_queue.eventfd_owner->submission_eventfd = NULL;
		mf_cdev_queue.eventfd_owner->completion_eventfd = NULL;
	}
	mf_cdev_queue.eventfd_owner = NULL;
	mf_cdev_eventfd_put(&mf_cdev_queue.submission_eventfd);
	mf_cdev_eventfd_put(&mf_cdev_queue.completion_eventfd);
	mf_cdev_payload_mark_offline_locked();
	if (mf_cdev_payload.owner != NULL) {
		mf_cdev_payload.owner->memory_allocated = false;
		mf_cdev_payload.owner = NULL;
		if (mf_cdev_payload.owner_ref_held) {
			mf_cdev_payload.owner_ref_held = false;
			kref_put(&mf_cdev_payload.refs, mf_cdev_payload_release);
		}
	}
	while (retired_count < MF_CDEV_REGISTERED_MEMORY_MAX_REGIONS &&
	       mf_cdev_registered_memory_take_locked(NULL, 0U, &retired[retired_count]))
		++retired_count;
	mutex_unlock(&mf_cdev_lock);
	while (retired_count > 0U) {
		--retired_count;
		mf_cdev_registered_memory_destroy(&retired[retired_count]);
	}
	mf_cdev_dma_provider_unregister();
}

module_init(mf_cdev_init);
module_exit(mf_cdev_exit);

MODULE_DESCRIPTION("MetaFlux local character-device transport");
MODULE_LICENSE("GPL");
