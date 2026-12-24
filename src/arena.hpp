#pragma once
// Scratch memory that is never zero-filled.
//
//   RawArena      one growing block: mmap (2 MiB aligned + MADV_HUGEPAGE when large) on Linux and
//                 macOS, VirtualAlloc on Windows. From pyr53/src/hugebuf.h.
//   Carver        cuts a block into 64-byte aligned slices. Run it once over nullptr to get the
//                 size, then over the block to get the pointers: one layout for both.
//   UninitVector  std::vector whose resize() leaves new elements uninitialized.
//
// Under AddressSanitizer the arena comes from operator new, and every slice is followed by a
// poisoned red zone; a plain mmap block would hide overruns from the sanitizer.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#if defined(__SANITIZE_ADDRESS__)
#define PALIC_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define PALIC_ASAN 1
#endif
#endif

#if defined(PALIC_ASAN)
// Declared here: some compiler installs ship the runtime without sanitizer/asan_interface.h.
extern "C" void __asan_poison_memory_region(void const volatile* addr, size_t size);
extern "C" void __asan_unpoison_memory_region(void const volatile* addr, size_t size);
#elif defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace palic {

#if defined(PALIC_ASAN)
constexpr size_t kRedZone = 64;
#else
constexpr size_t kRedZone = 0;
#endif

class RawArena {
public:
    RawArena() = default;
    ~RawArena() { release(); }
    RawArena(const RawArena&) = delete;
    RawArena& operator=(const RawArena&) = delete;

    // At least `bytes` of memory with arbitrary contents, 64-byte aligned.
    uint8_t* reserve(size_t bytes) {
        if (bytes <= cap_) return base_;
        release();
#if !defined(PALIC_ASAN) && (defined(__linux__) || defined(__APPLE__))
        constexpr size_t kHuge = size_t(2) << 20;
        const size_t len = bytes >= kHuge ? bytes + kHuge : bytes;
        void* raw = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (raw == MAP_FAILED) throw std::bad_alloc();
        uintptr_t addr = uintptr_t(raw);
        if (bytes >= kHuge) {
            addr = (addr + kHuge - 1) & ~uintptr_t(kHuge - 1);
#ifdef __linux__
            madvise(reinterpret_cast<void*>(addr), bytes, MADV_HUGEPAGE);
#endif
        }
        raw_ = raw;
        raw_len_ = len;
        base_ = reinterpret_cast<uint8_t*>(addr);
#elif !defined(PALIC_ASAN) && defined(_WIN32)
        raw_ = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!raw_) throw std::bad_alloc();
        base_ = static_cast<uint8_t*>(raw_);
#else
        raw_ = ::operator new(bytes, std::align_val_t(64));
        base_ = static_cast<uint8_t*>(raw_);
#endif
        cap_ = bytes;
        return base_;
    }

    void release() noexcept {
        if (!raw_) return;
#if !defined(PALIC_ASAN) && (defined(__linux__) || defined(__APPLE__))
        munmap(raw_, raw_len_);
#elif !defined(PALIC_ASAN) && defined(_WIN32)
        VirtualFree(raw_, 0, MEM_RELEASE);
#else
#if defined(PALIC_ASAN)
        __asan_unpoison_memory_region(base_, cap_);
#endif
        ::operator delete(raw_, std::align_val_t(64));
#endif
        raw_ = nullptr;
        base_ = nullptr;
        raw_len_ = cap_ = 0;
    }

    size_t capacity() const { return cap_; }

private:
    void* raw_ = nullptr;
    uint8_t* base_ = nullptr;
    size_t raw_len_ = 0, cap_ = 0;
};

class Carver {
public:
    explicit Carver(uint8_t* base) : base_(base) {
#if defined(PALIC_ASAN)
        poison_ = base != nullptr;
#endif
    }

    template <class T>
    T* take(size_t n) {
        const size_t bytes = n * sizeof(T);
        const size_t step = ((bytes + 63) & ~size_t(63)) + kRedZone;
        T* p = base_ ? reinterpret_cast<T*>(base_ + used_) : nullptr;
#if defined(PALIC_ASAN)
        if (poison_) {
            __asan_unpoison_memory_region(base_ + used_, bytes);
            __asan_poison_memory_region(base_ + used_ + bytes, step - bytes);
        }
#endif
        used_ += step;
        return p;
    }

    size_t used() const { return used_; }

private:
    uint8_t* base_;
    size_t used_ = 0;
#if defined(PALIC_ASAN)
    bool poison_ = false;
#endif
};

template <class T>
struct DefaultInitAlloc : std::allocator<T> {
    template <class U> struct rebind { using other = DefaultInitAlloc<U>; };
    DefaultInitAlloc() = default;
    template <class U> DefaultInitAlloc(const DefaultInitAlloc<U>&) noexcept {}
    template <class U> void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }
    template <class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
};

template <class T>
using UninitVector = std::vector<T, DefaultInitAlloc<T>>;

}  // namespace palic
