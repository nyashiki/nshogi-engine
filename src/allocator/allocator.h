//
// Copyright (c) 2025-2026 @nyashiki
//
// This software is licensed under the MIT license.
// For details, see the LICENSE file in the root of this repository.
//
// SPDX-License-Identifier: MIT
//

#ifndef NSHOGI_ENGINE_ALLOCATOR_ALLOCATOR_H
#define NSHOGI_ENGINE_ALLOCATOR_ALLOCATOR_H

#include <cstddef>

namespace nshogi {
namespace engine {
namespace allocator {

class Allocator {
 public:
    virtual ~Allocator() {
    }

    // Before calling this function, one must have responsibility
    // to have called free() for all memory allocated by calling malloc().
    virtual void resize(std::size_t Size) = 0;
    virtual void* malloc(std::size_t Size) = 0;
    virtual void free(void* Mem) = 0;

    virtual std::size_t getTotal() const = 0;
    virtual std::size_t getUsed() const = 0;
    virtual std::size_t getFree() const = 0;

    // A change lets the search retry allocations it previously could not
    // satisfy. Size-class allocators can expose reclamation even when total
    // free bytes stay the same.
    virtual std::size_t getAvailabilityVersion() const {
        return getFree();
    }
};

} // namespace allocator
} // namespace engine
} // namespace nshogi

#endif // #ifndef NSHOGI_ENGINE_ALLOCATOR_ALLOCATOR_H
