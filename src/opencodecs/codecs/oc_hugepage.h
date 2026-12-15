/* oc_hugepage.h: ask for huge pages under a large output buffer.
 *
 * A bytes object of many megabytes is a fresh mapping from malloc, and
 * the first write to each of its 4 KB pages takes a page fault. On a
 * kernel whose transparent huge pages are in "madvise" mode (the usual
 * default) a region advised MADV_HUGEPAGE faults in 2 MB at a time
 * instead. NumPy advises every array of 4 MB or more this way, so an
 * imagecodecs function that returns an ndarray gets it and one of ours
 * that returns bytes did not: delta encode of 32 MB of uint16 took 8193
 * faults and 16.1 ms against imagecodecs' 528 and 5.7 ms (Linux x86_64).
 *
 * Keyed on the capability, not the operating system: where <sys/mman.h>
 * or MADV_HUGEPAGE is missing (Windows, macOS) the call does nothing.
 * Call it before the first write; pages already touched keep 4 KB. */
#ifndef OC_HUGEPAGE_H
#define OC_HUGEPAGE_H

#include <stddef.h>
#include <stdint.h>

#if defined(__has_include)
#  if __has_include(<sys/mman.h>)
#    include <sys/mman.h>
#  endif
#endif

static inline void oc_advise_hugepages(void *p, size_t n)
{
#ifdef MADV_HUGEPAGE
    const uintptr_t huge = (uintptr_t)1 << 21;
    if (n < ((size_t)4 << 20))        /* NumPy's threshold */
        return;
    /* madvise wants page-aligned bounds; advise the 2 MB-aligned
     * interior, the only part huge pages can back anyway. */
    uintptr_t a = ((uintptr_t)p + huge - 1) & ~(huge - 1);
    uintptr_t b = ((uintptr_t)p + n) & ~(huge - 1);
    if (b > a)
        (void)madvise((void *)a, (size_t)(b - a), MADV_HUGEPAGE);
#else
    (void)p;
    (void)n;
#endif
}

#endif
