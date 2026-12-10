//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#include "evalcache.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <shared_mutex>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace nshogi {
namespace engine {
namespace mcts {

std::size_t EvalCache::allocationBytes(uint16_t Capacity) {
    if (Capacity == 0) {
        return 0;
    }
    constexpr std::size_t Alignment = alignof(std::max_align_t);
    return ((entryBytes(Capacity) + Alignment - 1) & ~(Alignment - 1)) +
           2 * sizeof(std::size_t);
}

std::size_t EvalCache::computeMemoryLimit(std::size_t MemoryMB) {
    constexpr std::size_t MiB = 1024 * 1024;
    if (MemoryMB > std::numeric_limits<std::size_t>::max() / MiB) {
        throw std::bad_alloc();
    }
    return std::max<std::size_t>(4096, MemoryMB * MiB);
}

std::size_t EvalCache::computeNumBuckets(std::size_t MemoryBytes) {
    // Preserve the previous number of hash ways for a given memory setting.
    // This is only an index-sizing estimate, not a per-entry allocation or
    // size limit. Actual payload storage is lazy and budgeted independently.
    constexpr std::size_t EstimatedBytesPerWay = 320;
    constexpr std::size_t EstimatedBucketBytes =
        NUM_WAYS * EstimatedBytesPerWay;
    return std::clamp<std::size_t>(MemoryBytes / EstimatedBucketBytes, 1,
                                   UINT32_MAX);
}

EvalCache::EvalCache(std::size_t MemorySize)
    : MemoryLimit(computeMemoryLimit(MemorySize))
    , NumBuckets(computeNumBuckets(MemoryLimit))
    , HeaderBytes(NumBuckets * sizeof(Bucket))
    , PayloadLimit(MemoryLimit - HeaderBytes)
    , Buckets([this]() -> Bucket* {
#if defined(__linux__)
        void* Ptr = ::mmap(nullptr, HeaderBytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (Ptr == MAP_FAILED) {
            throw std::bad_alloc();
        }
        ::madvise(Ptr, HeaderBytes, MADV_HUGEPAGE);
#else
        void* Ptr =
            ::operator new(HeaderBytes, std::align_val_t{alignof(Bucket)});
#endif
        return static_cast<Bucket*>(Ptr);
    }()) {
    for (std::size_t I = 0; I < NumBuckets; ++I) {
        new (&Buckets[I]) Bucket{};
    }
}

EvalCache::~EvalCache() {
    for (std::size_t I = 0; I < NumBuckets; ++I) {
        Buckets[I].~Bucket();
    }
#if defined(__linux__)
    ::munmap(Buckets, HeaderBytes);
#else
    ::operator delete(Buckets, std::align_val_t{alignof(Bucket)});
#endif
}

std::size_t EvalCache::getMemoryUsed() const {
    return HeaderBytes + PayloadBytes.load(std::memory_order_relaxed);
}

std::size_t EvalCache::getMemoryLimit() const {
    return MemoryLimit;
}

void EvalCache::clear() {
    std::destroy_n(Buckets, NumBuckets);
    std::uninitialized_value_construct_n(Buckets, NumBuckets);
    PayloadBytes.store(0, std::memory_order_relaxed);
    EvictionCursor.store(0, std::memory_order_relaxed);
}

std::size_t EvalCache::bucketIndex(uint64_t Hash) const {
    return (std::size_t)(((Hash >> 32) * (uint64_t)NumBuckets) >> 32);
}

EvalCache::EntryHeader EvalCache::Bucket::header(std::size_t Way) const {
    EntryHeader Header;
    std::memcpy(&Header, Data[Way].get(), sizeof(Header));
    return Header;
}

std::size_t EvalCache::leastRecent(const Bucket* B, std::size_t ExcludedWay,
                                   uint16_t MinCapacity) {
    std::size_t Victim = NUM_WAYS;
    uint8_t MinRecency = 0;
    for (std::size_t W = 0; W < NUM_WAYS; ++W) {
        if (W == ExcludedWay || B->Capacity[W] < MinCapacity) {
            continue;
        }
        const uint8_t R = B->Recency[W].load(std::memory_order_relaxed);
        if (Victim == NUM_WAYS || R < MinRecency) {
            MinRecency = R;
            Victim = W;
        }
    }
    return Victim;
}

void EvalCache::erase(Bucket* B, std::size_t Way) {
    const std::size_t Bytes = allocationBytes(B->Capacity[Way]);
    B->Data[Way].reset();
    B->Capacity[Way] = 0;
    B->KeyLow[Way].store(0, std::memory_order_relaxed);
    PayloadBytes.fetch_sub(Bytes, std::memory_order_relaxed);
}

bool EvalCache::reserve(std::size_t Bytes) {
    std::size_t Previous = PayloadBytes.load(std::memory_order_relaxed);
    while (Bytes <= PayloadLimit - Previous) {
        if (PayloadBytes.compare_exchange_weak(Previous, Previous + Bytes,
                                               std::memory_order_relaxed,
                                               std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

bool EvalCache::reclaimAndReserve(std::size_t Bytes, std::size_t BIdx,
                                  std::size_t Slot) {
    const auto Reclaim = [&](Bucket* B, std::size_t ExcludedWay) {
        for (auto Victim = leastRecent(B, ExcludedWay); Victim != NUM_WAYS;
             Victim = leastRecent(B, ExcludedWay)) {
            erase(B, Victim);
            if (reserve(Bytes)) {
                return true;
            }
        }
        return false;
    };
    if (reserve(Bytes) || Reclaim(&Buckets[BIdx], Slot)) {
        return true;
    }
    // Used only when a new entry cannot fit even after local evictions.
    // An oversized entry can borrow space from other buckets; there is no
    // fixed per-bucket payload limit. Never wait on another bucket's readers.
    for (std::size_t I = 0; I < NumBuckets; ++I) {
        const std::size_t Idx =
            EvictionCursor.fetch_add(1, std::memory_order_relaxed) % NumBuckets;
        if (Idx == BIdx) {
            continue;
        }
        Bucket* B = &Buckets[Idx];
        std::unique_lock Guard(*B, std::try_to_lock);
        if (Guard.owns_lock() && Reclaim(B, NUM_WAYS)) {
            return true;
        }
    }
    return false;
}

bool EvalCache::prepareSlot(std::size_t BIdx, std::size_t& Slot,
                            uint16_t NumMoves) {
    Bucket* B = &Buckets[BIdx];
    const uint16_t OldCapacity = B->Capacity[Slot];
    const std::size_t OldBytes = allocationBytes(OldCapacity);
    const std::size_t NewBytes = allocationBytes(NumMoves);
    // Keep small variations in policy width in place. Reclaim larger gaps
    // so a stream of short policies can still populate a full cache.
    if (NumMoves <= OldCapacity &&
        OldBytes - NewBytes <= 2 * alignof(std::max_align_t)) {
        return true;
    }

    if (NewBytes > OldBytes && !reserve(NewBytes - OldBytes)) {
        // A full table may already have a way wide enough. Reuse the
        // oldest such way before evicting any extra entries.
        const auto Fitting = leastRecent(B, Slot, NumMoves);
        if (Fitting != NUM_WAYS) {
            Slot = Fitting;
            return true;
        }
        if (!reclaimAndReserve(NewBytes - OldBytes, BIdx, Slot)) {
            return false;
        }
    }

    std::unique_ptr<std::byte[]> Data(
        new (std::nothrow) std::byte[entryBytes(NumMoves)]);
    if (!Data) {
        if (NewBytes > OldBytes) {
            PayloadBytes.fetch_sub(NewBytes - OldBytes,
                                   std::memory_order_relaxed);
        }
        // A failed attempt to shed excess capacity can use the old buffer.
        return NumMoves <= OldCapacity;
    }
    B->Data[Slot] = std::move(Data);
    B->Capacity[Slot] = NumMoves;
    if (OldBytes > NewBytes) {
        PayloadBytes.fetch_sub(OldBytes - NewBytes, std::memory_order_relaxed);
    }
    return true;
}

bool EvalCache::store(uint64_t Hash, uint16_t NumM, const float* P, float WR,
                      float D) {
    if (NumM == 0 || allocationBytes(NumM) > PayloadLimit) {
        return false;
    }
    const std::size_t BIdx = bucketIndex(Hash);
    Bucket* B = &Buckets[BIdx];
    std::unique_lock Guard(*B, std::try_to_lock);
    if (!Guard.owns_lock()) {
        return false;
    }

    const auto KeyLow = static_cast<uint32_t>(Hash);
    const auto KeyHigh = static_cast<uint32_t>(Hash >> 32);
    std::size_t Slot = NUM_WAYS;
    for (std::size_t W = 0; W < NUM_WAYS; ++W) {
        if (B->Capacity[W] == 0) {
            if (Slot == NUM_WAYS) {
                Slot = W;
            }
        } else if (B->KeyLow[W].load(std::memory_order_relaxed) == KeyLow) {
            const auto Header = B->header(W);
            if (Header.KeyHigh == KeyHigh && Header.NumMoves == NumM) {
                B->Recency[W].store(255, std::memory_order_relaxed);
                return true;
            }
        }
    }
    if (Slot == NUM_WAYS) {
        Slot = leastRecent(B, NUM_WAYS);
    }
    if (!prepareSlot(BIdx, Slot, NumM)) {
        return false;
    }
    const EntryHeader Header{KeyHigh, NumM, WR, D};
    auto* Data = B->Data[Slot].get();
    std::memcpy(Data, &Header, sizeof(Header));
    std::memcpy(Data + sizeof(Header), P, sizeof(float) * NumM);
    B->KeyLow[Slot].store(KeyLow, std::memory_order_relaxed);
    for (std::size_t W = 0; W < NUM_WAYS; ++W) {
        if (W == Slot) {
            B->Recency[W].store(255, std::memory_order_relaxed);
        } else {
            const uint8_t R = B->Recency[W].load(std::memory_order_relaxed);
            B->Recency[W].store((uint8_t)(R >> 1), std::memory_order_relaxed);
        }
    }
    return true;
}

bool EvalCache::load(uint64_t Hash, EvalInfo* EI) {
    Bucket* B = &Buckets[bucketIndex(Hash)];
    const auto KeyLow = static_cast<uint32_t>(Hash);
    for (std::size_t W = 0; W < NUM_WAYS; ++W) {
        if (B->KeyLow[W].load(std::memory_order_relaxed) != KeyLow) {
            continue;
        }
        std::shared_lock Guard(*B, std::try_to_lock);
        if (!Guard.owns_lock()) {
            return false;
        }
        if (B->Capacity[W] == 0 ||
            B->KeyLow[W].load(std::memory_order_relaxed) != KeyLow) {
            continue;
        }
        const auto Header = B->header(W);
        if (Header.KeyHigh != static_cast<uint32_t>(Hash >> 32)) {
            continue;
        }
        const auto NumM = static_cast<uint16_t>(Header.NumMoves);
        try {
            if (EI->Policy.size() < NumM) {
                EI->Policy.resize(NumM);
            }
        } catch (const std::bad_alloc&) {
            return false;
        }
        EI->NumMoves = NumM;
        EI->WinRate = Header.WinRate;
        EI->DrawRate = Header.DrawRate;
        std::memcpy(EI->Policy.data(), B->Data[W].get() + sizeof(EntryHeader),
                    sizeof(float) * NumM);
        B->Recency[W].store(255, std::memory_order_relaxed);
        return true;
    }
    return false;
}

bool EvalCache::load(const core::State& St, EvalInfo* EI) {
    return load(St.getHash(), EI);
}

} // namespace mcts
} // namespace engine
} // namespace nshogi
