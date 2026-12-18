/* ricecomp.c */
/*
  Copyright (Unpublished--all rights reserved under the copyright laws of
  the United States), U.S. Government as represented by the Administrator
  of the National Aeronautics and Space Administration.  No copyright is
  claimed in the United States under Title 17, U.S. Code.

  Permission to freely use, copy, modify, and distribute this software
  and its documentation without fee is hereby granted, provided that this
  copyright notice and disclaimer of warranty appears in all copies.

  DISCLAIMER:

  THE SOFTWARE IS PROVIDED 'AS IS' WITHOUT ANY WARRANTY OF ANY KIND,
  EITHER EXPRESSED, IMPLIED, OR STATUTORY, INCLUDING, BUT NOT LIMITED TO,
  ANY WARRANTY THAT THE SOFTWARE WILL CONFORM TO SPECIFICATIONS, ANY
  IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
  PURPOSE, AND FREEDOM FROM INFRINGEMENT, AND ANY WARRANTY THAT THE
  DOCUMENTATION WILL CONFORM TO THE SOFTWARE, OR ANY WARRANTY THAT THE
  SOFTWARE WILL BE ERROR FREE.  IN NO EVENT SHALL NASA BE LIABLE FOR ANY
  DAMAGES, INCLUDING, BUT NOT LIMITED TO, DIRECT, INDIRECT, SPECIAL OR
  CONSEQUENTIAL DAMAGES, ARISING OUT OF, RESULTING FROM, OR IN ANY WAY
  CONNECTED WITH THIS SOFTWARE, WHETHER OR NOT BASED UPON WARRANTY,
  CONTRACT, TORT , OR OTHERWISE, WHETHER OR NOT INJURY WAS SUSTAINED BY
  PERSONS OR PROPERTY OR OTHERWISE, AND WHETHER OR NOT LOSS WAS SUSTAINED
  FROM, OR AROSE OUT OF THE RESULTS OF, OR USE OF, THE SOFTWARE OR
  SERVICES PROVIDED HEREUNDER.
*/
/*
  Modifications applied by Christoph Gohlke:

  - Lint code.
  - Return error codes.

*/
/*
  The following code was written by Richard White at STScI and made
  available for use in CFITSIO in July 1999.  These routines were
  originally contained in 2 source files: rcomp.c and rdecomp.c,
  and the 'include' file now called ricecomp.h was originally called buffer.h.

  Note that beginning with CFITSIO v3.08, EOB checking was removed to improve
  speed, and so now the input compressed bytes buffers must have been
  allocated big enough so that they will never be overflowed. A simple
  rule of thumb that guarantees the buffer will be large enough is to make
  it 1% larger than the size of the input array of pixels that are being
  compressed.

*/

/*----------------------------------------------------------*/
/*                                                          */
/*    START OF SOURCE FILE ORIGINALLY CALLED rcomp.c        */
/*                                                          */
/*----------------------------------------------------------*/
/* @(#) rcomp.c 1.5 99/03/01 12:40:27 */
/* rcomp.c Compress image line using
 *  (1) Difference of adjacent pixels
 *  (2) Rice algorithm coding
 *
 * Returns number of bytes written to code buffer or
 * -1 on failure
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ricecomp.h"

/*
 * nonzero_count is lookup table giving number of bits in 8-bit values not
 * including leading zeros used in rdecomp_int, rdecomp_short and
 * rdecomp_byte
 */
static const int nonzero_count[256] = {
    0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8};

typedef unsigned char Buffer_t;

typedef struct {
    /* unsigned (an opencodecs change): the encoders shift bits off its
       top, which is undefined for a signed int */
    unsigned int bitbuffer; /* bit buffer */
    int bits_to_go;    /* bits to go in buffer */
    Buffer_t *start;   /* start of buffer */
    Buffer_t *current; /* current position in buffer */
    Buffer_t *end;     /* end of buffer */
} Buffer;

#define putcbuf(c, mf) ((*(mf->current)++ = c), 0)

static void
start_outputing_bits(Buffer *buffer);
static int
done_outputing_bits(Buffer *buffer);
static int
output_nbits(Buffer *buffer, int bits, int n);

/*  only used for diagnoistics
static int case1, case2, case3;
int fits_get_case(int *c1, int*c2, int*c3) {

  *c1 = case1;
  *c2 = case2;
  *c3 = case3;
  return(0);
}
*/

/* this routine used to be called 'rcomp'  (WDP) */
/*---------------------------------------------------------------------------*/

int
rcomp_int(
    int a[],          /* input array */
    int nx,           /* number of input pixels */
    unsigned char *c, /* output buffer */
    int clen,         /* max length of output */
    int nblock)       /* coding block size */
{
    Buffer bufmem, *buffer = &bufmem;
    /* int bsize; */
    int i, j, thisblock;
    int lastpix, nextpix, pdiff;
    int v, fs, fsmask, top, fsmax, fsbits, bbits;
    unsigned int lbitbuffer;
    int lbits_to_go;
    unsigned int psum;
    double pixelsum, dpsum;
    unsigned int *diff;

    /*
     * Original size of each pixel (bsize, bytes) and coding block
     * size (nblock, pixels)
     * Could make bsize a parameter to allow more efficient
     * compression of short & byte images.
     */
    /*    bsize = 4; */

    /*    nblock = 32; now an input parameter*/
    /*
     * From bsize derive:
     * FSBITS = # bits required to store FS
     * FSMAX = maximum value for FS
     * BBITS = bits/pixel for direct coding
     */

    /*
        switch (bsize) {
        case 1:
        fsbits = 3;
        fsmax = 6;
        break;
        case 2:
        fsbits = 4;
        fsmax = 14;
        break;
        case 4:
        fsbits = 5;
        fsmax = 25;
        break;
        default:
            ffpmsg("rdecomp: bsize must be 1, 2, or 4 bytes");
        return(-1);
        }
    */

    /* move out of switch block, to tweak performance */
    fsbits = 5;
    fsmax = 25;

    bbits = 1 << fsbits;

    /*
     * Set up buffer pointers
     */
    buffer->start = c;
    buffer->current = c;
    buffer->end = c + clen;
    buffer->bits_to_go = 8;
    /*
     * array for differences mapped to non-negative values
     */
    diff = (unsigned int *)malloc(nblock * sizeof(unsigned int));
    if (diff == (unsigned int *)NULL) {
        return RCOMP_ERROR_MEMORY;
    }
    /*
     * Code in blocks of nblock pixels
     */
    start_outputing_bits(buffer);

    /* write out first int value to the first 4 bytes of the buffer */
    if (output_nbits(buffer, a[0], 32) == EOF) {
        free(diff);
        return RCOMP_ERROR_EOB;
    }

    lastpix = a[0]; /* the first difference will always be zero */

    thisblock = nblock;
    for (i = 0; i < nx; i += nblock) {
        /* last block may be shorter */
        if (nx - i < nblock)
            thisblock = nx - i;
        /*
         * Compute differences of adjacent pixels and map them to unsigned
         * values. Note that this may overflow the integer variables -- that's
         * OK, because we can recover when decompressing.  If we were
         * compressing shorts or bytes, would want to do this arithmetic
         * with short/byte working variables (though diff will still be
         * passed as an int.)
         *
         * compute sum of mapped pixel values at same time
         * use double precision for sum to allow 32-bit integer inputs
         */
        pixelsum = 0.0;
        for (j = 0; j < thisblock; j++) {
            nextpix = a[i + j];
            /* In unsigned arithmetic (an opencodecs change): int pixels
               differ by more than an int holds, and signed overflow and a
               left shift of a negative value are undefined. The bits are
               the ones the wrapping the comment above relies on gives. */
            pdiff = (int)((unsigned int)nextpix - (unsigned int)lastpix);
            diff[j] =
                (pdiff < 0) ? ~((unsigned int)pdiff << 1) : ((unsigned int)pdiff << 1);
            pixelsum += diff[j];
            lastpix = nextpix;
        }

        /*
         * compute number of bits to split from sum
         */
        dpsum = (pixelsum - (thisblock / 2) - 1) / thisblock;
        if (dpsum < 0)
            dpsum = 0.0;
        psum = ((unsigned int)dpsum) >> 1;
        for (fs = 0; psum > 0; fs++) psum >>= 1;

        /*
         * write the codes
         * fsbits ID bits used to indicate split level
         */
        if (fs >= fsmax) {
            /* Special high entropy case when FS >= fsmax
             * Just write pixel difference values directly, no Rice coding at
             * all.
             */
            if (output_nbits(buffer, fsmax + 1, fsbits) == EOF) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
            for (j = 0; j < thisblock; j++) {
                if (output_nbits(buffer, diff[j], bbits) == EOF) {
                    free(diff);
                    return RCOMP_ERROR_EOB;
                }
            }
        } else if (fs == 0 && pixelsum == 0) {
            /*
             * special low entropy case when FS = 0 and pixelsum=0 (all
             * pixels in block are zero.)
             * Output a 0 and return
             */
            if (output_nbits(buffer, 0, fsbits) == EOF) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
        } else {
            /* normal case: not either very high or very low entropy */
            if (output_nbits(buffer, fs + 1, fsbits) == EOF) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
            fsmask = (1 << fs) - 1;
            /*
             * local copies of bit buffer to improve optimization
             */
            lbitbuffer = buffer->bitbuffer;
            lbits_to_go = buffer->bits_to_go;
            for (j = 0; j < thisblock; j++) {
                v = diff[j];
                top = v >> fs;
                /*
                 * top is coded by top zeros + 1
                 */
                if (lbits_to_go >= top + 1) {
                    lbitbuffer <<= top + 1;
                    lbitbuffer |= 1;
                    lbits_to_go -= top + 1;
                } else {
                    lbitbuffer <<= lbits_to_go;
                    putcbuf(lbitbuffer & 0xff, buffer);

                    for (top -= lbits_to_go; top >= 8; top -= 8) {
                        putcbuf(0, buffer);
                    }
                    lbitbuffer = 1;
                    lbits_to_go = 7 - top;
                }
                /*
                 * bottom FS bits are written without coding
                 * code is output_nbits, moved into this routine to reduce
                 * overheads This code potentially breaks if FS>24, so I am
                 * limiting FS to 24 by choice of FSMAX above.
                 */
                if (fs > 0) {
                    lbitbuffer <<= fs;
                    lbitbuffer |= v & fsmask;
                    lbits_to_go -= fs;
                    while (lbits_to_go <= 0) {
                        putcbuf((lbitbuffer >> (-lbits_to_go)) & 0xff, buffer);
                        lbits_to_go += 8;
                    }
                }
            }

            /* check if overflowed output buffer */
            if (buffer->current > buffer->end) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
            buffer->bitbuffer = lbitbuffer;
            buffer->bits_to_go = lbits_to_go;
        }
    }
    done_outputing_bits(buffer);
    free(diff);
    /*
     * return number of bytes used
     */
    return (int)(buffer->current - buffer->start);
}
/*---------------------------------------------------------------------------*/

int
rcomp_short(
    short a[],        /* input array */
    int nx,           /* number of input pixels */
    unsigned char *c, /* output buffer*/
    int clen,         /* max length of output */
    int nblock)       /* coding block size */
{
    Buffer bufmem, *buffer = &bufmem;
    /* int bsize; */
    int i, j, thisblock;

    /*
    NOTE: in principle, the following 2 variable could be declared as 'short'
    but in fact the code runs faster (on 32-bit Linux at least) as 'int'
    */
    int lastpix, nextpix;
    /* int pdiff; */
    short pdiff;
    int v, fs, fsmask, top, fsmax, fsbits, bbits;
    unsigned int lbitbuffer;
    int lbits_to_go;
    /* unsigned int psum; */
    unsigned short psum;
    double pixelsum, dpsum;
    unsigned int *diff;

    /*
     * Original size of each pixel (bsize, bytes) and coding block
     * size (nblock, pixels)
     * Could make bsize a parameter to allow more efficient
     * compression of short & byte images.
     */
    /*    bsize = 2; */

    /*    nblock = 32; now an input parameter */
    /*
     * From bsize derive:
     * FSBITS = # bits required to store FS
     * FSMAX = maximum value for FS
     * BBITS = bits/pixel for direct coding
     */

    /*
        switch (bsize) {
        case 1:
        fsbits = 3;
        fsmax = 6;
        break;
        case 2:
        fsbits = 4;
        fsmax = 14;
        break;
        case 4:
        fsbits = 5;
        fsmax = 25;
        break;
        default:
            ffpmsg("rdecomp: bsize must be 1, 2, or 4 bytes");
        return(-1);
        }
    */

    /* move these out of switch block to further tweak performance */
    fsbits = 4;
    fsmax = 14;

    bbits = 1 << fsbits;

    /*
     * Set up buffer pointers
     */
    buffer->start = c;
    buffer->current = c;
    buffer->end = c + clen;
    buffer->bits_to_go = 8;
    /*
     * array for differences mapped to non-negative values
     */
    diff = (unsigned int *)malloc(nblock * sizeof(unsigned int));
    if (diff == (unsigned int *)NULL) {
        return RCOMP_ERROR_MEMORY;
    }
    /*
     * Code in blocks of nblock pixels
     */
    start_outputing_bits(buffer);

    /* write out first short value to the first 2 bytes of the buffer */
    if (output_nbits(buffer, a[0], 16) == EOF) {
        free(diff);
        return RCOMP_ERROR_EOB;
    }

    lastpix = a[0]; /* the first difference will always be zero */

    thisblock = nblock;
    for (i = 0; i < nx; i += nblock) {
        /* last block may be shorter */
        if (nx - i < nblock)
            thisblock = nx - i;
        /*
         * Compute differences of adjacent pixels and map them to unsigned
         * values. Note that this may overflow the integer variables -- that's
         * OK, because we can recover when decompressing.  If we were
         * compressing shorts or bytes, would want to do this arithmetic
         * with short/byte working variables (though diff will still be
         * passed as an int.)
         *
         * compute sum of mapped pixel values at same time
         * use double precision for sum to allow 32-bit integer inputs
         */
        pixelsum = 0.0;
        for (j = 0; j < thisblock; j++) {
            nextpix = a[i + j];
            pdiff = (short)(nextpix - lastpix);
            diff[j] =
                (pdiff < 0) ? ~((unsigned int)pdiff << 1) : ((unsigned int)pdiff << 1);
            pixelsum += diff[j];
            lastpix = nextpix;
        }
        /*
         * compute number of bits to split from sum
         */
        dpsum = (pixelsum - (thisblock / 2) - 1) / thisblock;
        if (dpsum < 0)
            dpsum = 0.0;
        /* psum = ((unsigned int) dpsum ) >> 1; */
        psum = ((unsigned short)dpsum) >> 1;
        for (fs = 0; psum > 0; fs++) psum >>= 1;

        /*
         * write the codes
         * fsbits ID bits used to indicate split level
         */
        if (fs >= fsmax) {
            /* case3++; */
            /* Special high entropy case when FS >= fsmax
             * Just write pixel difference values directly, no Rice coding at
             * all.
             */
            if (output_nbits(buffer, fsmax + 1, fsbits) == EOF) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
            for (j = 0; j < thisblock; j++) {
                if (output_nbits(buffer, diff[j], bbits) == EOF) {
                    free(diff);
                    return RCOMP_ERROR_EOB;
                }
            }
        } else if (fs == 0 && pixelsum == 0) {
            /* case1++; */
            /*
             * special low entropy case when FS = 0 and pixelsum=0 (all
             * pixels in block are zero.)
             * Output a 0 and return
             */
            if (output_nbits(buffer, 0, fsbits) == EOF) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
        } else {
            /* case2++; */
            /* normal case: not either very high or very low entropy */
            if (output_nbits(buffer, fs + 1, fsbits) == EOF) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
            fsmask = (1 << fs) - 1;
            /*
             * local copies of bit buffer to improve optimization
             */
            lbitbuffer = buffer->bitbuffer;
            lbits_to_go = buffer->bits_to_go;
            for (j = 0; j < thisblock; j++) {
                v = diff[j];
                top = v >> fs;
                /*
                 * top is coded by top zeros + 1
                 */
                if (lbits_to_go >= top + 1) {
                    lbitbuffer <<= top + 1;
                    lbitbuffer |= 1;
                    lbits_to_go -= top + 1;
                } else {
                    lbitbuffer <<= lbits_to_go;
                    putcbuf(lbitbuffer & 0xff, buffer);
                    for (top -= lbits_to_go; top >= 8; top -= 8) {
                        putcbuf(0, buffer);
                    }
                    lbitbuffer = 1;
                    lbits_to_go = 7 - top;
                }
                /*
                 * bottom FS bits are written without coding
                 * code is output_nbits, moved into this routine to reduce
                 * overheads This code potentially breaks if FS>24, so I am
                 * limiting FS to 24 by choice of FSMAX above.
                 */
                if (fs > 0) {
                    lbitbuffer <<= fs;
                    lbitbuffer |= v & fsmask;
                    lbits_to_go -= fs;
                    while (lbits_to_go <= 0) {
                        putcbuf((lbitbuffer >> (-lbits_to_go)) & 0xff, buffer);
                        lbits_to_go += 8;
                    }
                }
            }
            /* check if overflowed output buffer */
            if (buffer->current > buffer->end) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
            buffer->bitbuffer = lbitbuffer;
            buffer->bits_to_go = lbits_to_go;
        }
    }
    done_outputing_bits(buffer);
    free(diff);
    /*
     * return number of bytes used
     */
    return (int)(buffer->current - buffer->start);
}
/*---------------------------------------------------------------------------*/

int
rcomp_byte(
    signed char a[],  /* input array */
    int nx,           /* number of input pixels */
    unsigned char *c, /* output buffer */
    int clen,         /* max length of output */
    int nblock)       /* coding block size */
{
    Buffer bufmem, *buffer = &bufmem;
    /* int bsize; */
    int i, j, thisblock;

    /*
    NOTE: in principle, the following 2 variable could be declared as 'short'
    but in fact the code runs faster (on 32-bit Linux at least) as 'int'
    */
    int lastpix, nextpix;
    /* int pdiff; */
    signed char pdiff;
    int v, fs, fsmask, top, fsmax, fsbits, bbits;
    unsigned int lbitbuffer;
    int lbits_to_go;
    /* unsigned int psum; */
    unsigned char psum;
    double pixelsum, dpsum;
    unsigned int *diff;

    /*
     * Original size of each pixel (bsize, bytes) and coding block
     * size (nblock, pixels)
     * Could make bsize a parameter to allow more efficient
     * compression of short & byte images.
     */
    /*    bsize = 1; */

    /*    nblock = 32; now an input parameter */
    /*
     * From bsize derive:
     * FSBITS = # bits required to store FS
     * FSMAX = maximum value for FS
     * BBITS = bits/pixel for direct coding
     */

    /*
        switch (bsize) {
        case 1:
        fsbits = 3;
        fsmax = 6;
        break;
        case 2:
        fsbits = 4;
        fsmax = 14;
        break;
        case 4:
        fsbits = 5;
        fsmax = 25;
        break;
        default:
            ffpmsg("rdecomp: bsize must be 1, 2, or 4 bytes");
        return(-1);
        }
    */

    /* move these out of switch block to further tweak performance */
    fsbits = 3;
    fsmax = 6;
    bbits = 1 << fsbits;

    /*
     * Set up buffer pointers
     */
    buffer->start = c;
    buffer->current = c;
    buffer->end = c + clen;
    buffer->bits_to_go = 8;
    /*
     * array for differences mapped to non-negative values
     */
    diff = (unsigned int *)malloc(nblock * sizeof(unsigned int));
    if (diff == (unsigned int *)NULL) {
        return RCOMP_ERROR_MEMORY;
    }
    /*
     * Code in blocks of nblock pixels
     */
    start_outputing_bits(buffer);

    /* write out first byte value to the first  byte of the buffer */
    if (output_nbits(buffer, a[0], 8) == EOF) {
        free(diff);
        return RCOMP_ERROR_EOB;
    }

    lastpix = a[0]; /* the first difference will always be zero */

    thisblock = nblock;
    for (i = 0; i < nx; i += nblock) {
        /* last block may be shorter */
        if (nx - i < nblock)
            thisblock = nx - i;
        /*
         * Compute differences of adjacent pixels and map them to unsigned
         * values. Note that this may overflow the integer variables -- that's
         * OK, because we can recover when decompressing.  If we were
         * compressing shorts or bytes, would want to do this arithmetic
         * with short/byte working variables (though diff will still be
         * passed as an int.)
         *
         * compute sum of mapped pixel values at same time
         * use double precision for sum to allow 32-bit integer inputs
         */
        pixelsum = 0.0;
        for (j = 0; j < thisblock; j++) {
            nextpix = a[i + j];
            pdiff = (char)(nextpix - lastpix);
            diff[j] =
                (pdiff < 0) ? ~((unsigned int)pdiff << 1) : ((unsigned int)pdiff << 1);
            pixelsum += diff[j];
            lastpix = nextpix;
        }
        /*
         * compute number of bits to split from sum
         */
        dpsum = (pixelsum - (thisblock / 2) - 1) / thisblock;
        if (dpsum < 0)
            dpsum = 0.0;
        /* psum = ((unsigned int) dpsum ) >> 1; */
        psum = ((unsigned char)dpsum) >> 1;
        for (fs = 0; psum > 0; fs++) psum >>= 1;

        /*
         * write the codes
         * fsbits ID bits used to indicate split level
         */
        if (fs >= fsmax) {
            /* Special high entropy case when FS >= fsmax
             * Just write pixel difference values directly, no Rice coding at
             * all.
             */
            if (output_nbits(buffer, fsmax + 1, fsbits) == EOF) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
            for (j = 0; j < thisblock; j++) {
                if (output_nbits(buffer, diff[j], bbits) == EOF) {
                    free(diff);
                    return RCOMP_ERROR_EOB;
                }
            }
        } else if (fs == 0 && pixelsum == 0) {
            /*
             * special low entropy case when FS = 0 and pixelsum=0 (all
             * pixels in block are zero.)
             * Output a 0 and return
             */
            if (output_nbits(buffer, 0, fsbits) == EOF) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
        } else {
            /* normal case: not either very high or very low entropy */
            if (output_nbits(buffer, fs + 1, fsbits) == EOF) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
            fsmask = (1 << fs) - 1;
            /*
             * local copies of bit buffer to improve optimization
             */
            lbitbuffer = buffer->bitbuffer;
            lbits_to_go = buffer->bits_to_go;
            for (j = 0; j < thisblock; j++) {
                v = diff[j];
                top = v >> fs;
                /*
                 * top is coded by top zeros + 1
                 */
                if (lbits_to_go >= top + 1) {
                    lbitbuffer <<= top + 1;
                    lbitbuffer |= 1;
                    lbits_to_go -= top + 1;
                } else {
                    lbitbuffer <<= lbits_to_go;
                    putcbuf(lbitbuffer & 0xff, buffer);
                    for (top -= lbits_to_go; top >= 8; top -= 8) {
                        putcbuf(0, buffer);
                    }
                    lbitbuffer = 1;
                    lbits_to_go = 7 - top;
                }
                /*
                 * bottom FS bits are written without coding
                 * code is output_nbits, moved into this routine to reduce
                 * overheads This code potentially breaks if FS>24, so I am
                 * limiting FS to 24 by choice of FSMAX above.
                 */
                if (fs > 0) {
                    lbitbuffer <<= fs;
                    lbitbuffer |= v & fsmask;
                    lbits_to_go -= fs;
                    while (lbits_to_go <= 0) {
                        putcbuf((lbitbuffer >> (-lbits_to_go)) & 0xff, buffer);
                        lbits_to_go += 8;
                    }
                }
            }
            /* check if overflowed output buffer */
            if (buffer->current > buffer->end) {
                free(diff);
                return RCOMP_ERROR_EOB;
            }
            buffer->bitbuffer = lbitbuffer;
            buffer->bits_to_go = lbits_to_go;
        }
    }
    done_outputing_bits(buffer);
    free(diff);
    /*
     * return number of bytes used
     */
    return (int)(buffer->current - buffer->start);
}
/*---------------------------------------------------------------------------*/
/* bit_output.c
 *
 * Bit output routines
 * Procedures return zero on success, EOF on end-of-buffer
 *
 * Programmer: R. White     Date: 20 July 1998
 */

/* Initialize for bit output */

static void
start_outputing_bits(Buffer *buffer)
{
    /*
     * Buffer is empty to start with
     */
    buffer->bitbuffer = 0;
    buffer->bits_to_go = 8;
}

/*---------------------------------------------------------------------------*/
/* Output N bits (N must be <= 32) */

static int
output_nbits(Buffer *buffer, int bits, int n)
{
    /* local copies */
    unsigned int lbitbuffer;
    int lbits_to_go;
    /* AND mask for the right-most n bits */
    static unsigned int mask[33] = {
        0,          0x1,        0x3,       0x7,       0xf,       0x1f,
        0x3f,       0x7f,       0xff,      0x1ff,     0x3ff,     0x7ff,
        0xfff,      0x1fff,     0x3fff,    0x7fff,    0xffff,    0x1ffff,
        0x3ffff,    0x7ffff,    0xfffff,   0x1fffff,  0x3fffff,  0x7fffff,
        0xffffff,   0x1ffffff,  0x3ffffff, 0x7ffffff, 0xfffffff, 0x1fffffff,
        0x3fffffff, 0x7fffffff, 0xffffffff};

    /*
     * insert bits at end of bitbuffer
     */
    lbitbuffer = buffer->bitbuffer;
    lbits_to_go = buffer->bits_to_go;
    if (lbits_to_go + n > 32) {
        /*
         * special case for large n: put out the top lbits_to_go bits first
         * note that 0 < lbits_to_go <= 8
         */
        lbitbuffer <<= lbits_to_go;
        /* lbitbuffer |= (bits>>(n-lbits_to_go)) & ((1<<lbits_to_go)-1); */
        lbitbuffer |= (bits >> (n - lbits_to_go)) & *(mask + lbits_to_go);
        putcbuf(lbitbuffer & 0xff, buffer);
        n -= lbits_to_go;
        lbits_to_go = 8;
    }
    lbitbuffer <<= n;
    /*    lbitbuffer |= ( bits & ((1<<n)-1) ); */
    lbitbuffer |= (bits & *(mask + n));
    lbits_to_go -= n;
    while (lbits_to_go <= 0) {
        /*
         * bitbuffer full, put out top 8 bits
         */
        putcbuf((lbitbuffer >> (-lbits_to_go)) & 0xff, buffer);
        lbits_to_go += 8;
    }
    buffer->bitbuffer = lbitbuffer;
    buffer->bits_to_go = lbits_to_go;
    return RCOMP_OK;
}
/*---------------------------------------------------------------------------*/
/* Flush out the last bits */

static int
done_outputing_bits(Buffer *buffer)
{
    if (buffer->bits_to_go < 8) {
        putcbuf((Buffer_t)(buffer->bitbuffer << buffer->bits_to_go), buffer);

        /* if (putcbuf(buffer->bitbuffer<<buffer->bits_to_go,buffer) == EOF)
                return(EOF);
        */
    }
    return RCOMP_OK;
}
/*---------------------------------------------------------------------------*/
/*----------------------------------------------------------*/
/*                                                          */
/*    START OF SOURCE FILE ORIGINALLY CALLED rdecomp.c      */
/*                                                          */
/*----------------------------------------------------------*/

/* @(#) rdecomp.c 1.4 99/03/01 12:38:41 */
/* rdecomp.c Decompress image line using
 *  (1) Difference of adjacent pixels
 *  (2) Rice algorithm coding
 *
 * Returns 0 on success or 1 on failure
 */

/*    moved these 'includes' to the beginning of the file (WDP)
#include <stdio.h>
#include <stdlib.h>
*/

/*---------------------------------------------------------------------------*/
/* The three decoders below differ only in pixel width, so they share their
   block loop (an opencodecs change). Two forms of it decode the same bit
   stream the same way:

   - RICE_FAST_BLOCKS reads through a 64-bit bit buffer, refilled eight
     bytes at a time, and finds a run of leading zeros with one count-
     leading-zeros. It runs only while a whole block fits well before the
     end of the input, so its refills stay in bounds.
   - RICE_DECODE_BLOCK is cfitsio's byte-at-a-time loop, which decodes the
     last blocks (and everything for input too short for the fast path),
     bounds checked on every byte, so it is exact to the last byte.

   On the 2048 x 2048 int16 stream of the imagecodecs benchmark the fast
   form decoded in 0.56x the time with Apple clang, 0.72x with GCC 15, and
   0.82x with MSVC.

   Every byte is bounds checked (also an opencodecs change). cfitsio checks
   for the end of the input only once per block, which lets a corrupt or
   truncated stream read past the buffer within a block: the run of
   leading zeros in a Rice code has no length limit, so the overrun is
   unbounded. A valid stream never reads past its last byte, so the checks
   do not change what one decodes to. */
#include "oc_load.h"

#define RICE_NEED_BYTE() \
    do { \
        if (c >= cend) \
            return RCOMP_ERROR_EOS; \
    } while (0)

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static __forceinline int rice_clz64(uint64_t x)
{
    unsigned long i;
    _BitScanReverse64(&i, x);
    return 63 - (int)i;
}
#else
static inline int rice_clz64(uint64_t x)
{
    return __builtin_clzll(x);
}
#endif

/* Decode the block of pixels starting at i into array[], as type T,
   cfitsio's way: b holds the nbits bits not yet used of the byte before c. */
#define RICE_DECODE_BLOCK(T) \
    do { \
        /* get the FS value from first fsbits */ \
        nbits -= fsbits; \
        while (nbits < 0) { \
            RICE_NEED_BYTE(); \
            b = (b << 8) | (*c++); \
            nbits += 8; \
        } \
        fs = (b >> nbits) - 1; \
        b &= (1 << nbits) - 1; \
        /* loop over the next block */ \
        imax = i + nblock; \
        if (imax > nx) \
            imax = nx; \
        if (fs < 0) { \
            /* low-entropy case, all zero differences */ \
            for (; i < imax; i++) array[i] = (T)lastpix; \
        } else if (fs == fsmax) { \
            /* high-entropy case, directly coded pixel values */ \
            for (; i < imax; i++) { \
                k = bbits - nbits; \
                /* k is 32 only when nbits, and so b, is 0: no shift by \
                   the full width, which is undefined */ \
                diff = k < 32 ? b << k : 0; \
                for (k -= 8; k >= 0; k -= 8) { \
                    RICE_NEED_BYTE(); \
                    b = *c++; \
                    diff |= b << k; \
                } \
                if (nbits > 0) { \
                    RICE_NEED_BYTE(); \
                    b = *c++; \
                    diff |= b >> (-k); \
                    b &= (1 << nbits) - 1; \
                } else { \
                    b = 0; \
                } \
                /* undo mapping and differencing; the unsigned \
                   arithmetic may wrap, which gives the right answer */ \
                if ((diff & 1) == 0) { \
                    diff = diff >> 1; \
                } else { \
                    diff = ~(diff >> 1); \
                } \
                array[i] = (T)(diff + lastpix); \
                lastpix = array[i]; \
            } \
        } else { \
            /* normal case, Rice coding */ \
            for (; i < imax; i++) { \
                /* count number of leading zeros */ \
                while (b == 0) { \
                    nbits += 8; \
                    RICE_NEED_BYTE(); \
                    b = *c++; \
                } \
                nzero = nbits - nonzero_count[b]; \
                nbits -= nzero + 1; \
                /* flip the leading one-bit */ \
                b ^= 1 << nbits; \
                /* get the FS trailing bits */ \
                nbits -= fs; \
                while (nbits < 0) { \
                    RICE_NEED_BYTE(); \
                    b = (b << 8) | (*c++); \
                    nbits += 8; \
                } \
                diff = ((unsigned int)nzero << fs) | (b >> nbits); \
                b &= (1 << nbits) - 1; \
                /* undo mapping and differencing */ \
                if ((diff & 1) == 0) { \
                    diff = diff >> 1; \
                } else { \
                    diff = ~(diff >> 1); \
                } \
                array[i] = (T)(diff + lastpix); \
                lastpix = array[i]; \
            } \
        } \
    } while (0)

/* Whole blocks through a 64-bit bit buffer, from c (the first coded byte)
   while at least `margin` bytes are left at the start of a block. buf
   holds the next cnt bits of the stream, most significant first, and
   zeros below them; p is the next byte to load, 8 * (p - c) bits after
   the cnt bits in buf. A refill loads the eight bytes at p.

   Bounds: apart from a run of leading zeros, a block consumes at most
   fsbits + nblock * 96 bits (per pixel, up to 63 zero bits within the
   buffer, the one bit that ends them, and at most 32 bits of value), so
   while p + margin <= cend at the start of a block, with margin
   nblock * 12 + 24 bytes, every refill in the block reads before cend.
   A run of leading zeros longer than the buffer refills in its own loop,
   which checks against the same margin. When a block cannot be finished
   that way, it is left for RICE_DECODE_BLOCK from its first bit, as is
   one whose FS is above fsmax: no encoder writes that (int pixels only,
   where 5 bits of FS reach 30), and cfitsio's 32-bit bit holder drops
   bits of such a code, so for the same result it decodes those.

   On return i is the first pixel not decoded and c, b, nbits describe
   the stream after the bits consumed, in RICE_DECODE_BLOCK's form. */
#define RICE_REFILL() \
    do { \
        buf |= oc_load_be64(p) >> cnt; \
        p += (63 - cnt) >> 3; \
        cnt |= 56; \
        /* the load also brought in bits past cnt: clear them, so that \
           buf == 0 and the count of leading zeros see only cnt bits */ \
        buf &= ~(((uint64_t)1 << (64 - cnt)) - 1); \
    } while (0)

#define RICE_FAST_BLOCKS(T) \
    do { \
        const unsigned char *const base = c; \
        const unsigned char *p = c; \
        uint64_t buf = 0; \
        int cnt = 0; \
        size_t used = 0; /* bits consumed by whole blocks */ \
        if ((size_t)(cend - p) < margin) \
            break; \
        while (i < nx && (size_t)(cend - p) >= margin) { \
            const int i0 = i; \
            const unsigned int lastpix0 = lastpix; \
            int ok = 1; \
            RICE_REFILL(); \
            fs = (int)(buf >> (64 - fsbits)) - 1; \
            buf <<= fsbits; \
            cnt -= fsbits; \
            if (fs > fsmax) \
                break; /* never written: decode it cfitsio's way */ \
            imax = i + nblock; \
            if (imax > nx) \
                imax = nx; \
            if (fs < 0) { \
                for (; i < imax; i++) array[i] = (T)lastpix; \
            } else if (fs == fsmax) { \
                for (; i < imax; i++) { \
                    RICE_REFILL(); \
                    diff = (unsigned int)(buf >> (64 - bbits)); \
                    buf <<= bbits; \
                    cnt -= bbits; \
                    diff = (diff & 1) ? ~(diff >> 1) : (diff >> 1); \
                    array[i] = (T)(diff + lastpix); \
                    lastpix = array[i]; \
                } \
            } else { \
                for (; i < imax; i++) { \
                    unsigned int zeros = 0; \
                    int z; \
                    RICE_REFILL(); \
                    while (buf == 0) { \
                        /* all cnt bits are zero: a long run */ \
                        zeros += (unsigned int)cnt; \
                        cnt = 0; \
                        if ((size_t)(cend - p) < margin) { \
                            ok = 0; \
                            break; \
                        } \
                        RICE_REFILL(); \
                    } \
                    if (!ok) \
                        break; \
                    z = rice_clz64(buf); \
                    zeros += (unsigned int)z; \
                    buf <<= z; \
                    buf <<= 1; \
                    cnt -= z + 1; \
                    if (cnt < fs) { \
                        RICE_REFILL(); \
                    } \
                    diff = zeros << fs; \
                    if (fs) { \
                        diff |= (unsigned int)(buf >> (64 - fs)); \
                        buf <<= fs; \
                        cnt -= fs; \
                    } \
                    diff = (diff & 1) ? ~(diff >> 1) : (diff >> 1); \
                    array[i] = (T)(diff + lastpix); \
                    lastpix = array[i]; \
                } \
            } \
            if (!ok) { \
                i = i0; \
                lastpix = lastpix0; \
                break; \
            } \
            used = (size_t)(p - base) * 8 - (size_t)cnt; \
        } \
        /* hand the stream after `used` bits to RICE_DECODE_BLOCK */ \
        c = (unsigned char *)base + (used + 7) / 8; \
        nbits = (int)((used + 7) / 8 * 8 - used); \
        b = nbits ? (unsigned int)(c[-1] & ((1u << nbits) - 1)) : 0; \
        fast = i > 0; \
    } while (0)

/* The loop over blocks, after the first pixel: c and cend set, lastpix
   holding the first pixel, bsize, fsbits, and fsmax the width's
   constants. */
#define RICE_DECODE(T) \
    do { \
        const int bbits = 1 << fsbits; \
        const size_t margin = (size_t)nblock * 12 + 24; \
        int fast = 0; \
        i = 0; \
        if (nblock > 0 && nblock <= (1 << 24)) \
            RICE_FAST_BLOCKS(T); \
        if (!fast) { \
            /* cfitsio's start: the first coded byte, read eagerly */ \
            RICE_NEED_BYTE(); \
            b = *c++;  /* bit buffer */ \
            nbits = 8; /* number of bits remaining in b */ \
        } \
        while (i < nx) { \
            RICE_DECODE_BLOCK(T); \
            if (c > cend) { \
                return RCOMP_ERROR_EOS; \
            } \
        } \
        if (c < cend) { \
            return RCOMP_WARN_UNUSED; \
        } \
        return RCOMP_OK; \
    } while (0)

/* this routine used to be called 'rdecomp'  (WDP) */

int
rdecomp_int(
    unsigned char *c,     /* input buffer */
    int clen,             /* length of input */
    unsigned int array[], /* output array */
    int nx,               /* number of output pixels */
    int nblock)           /* coding block size */
{
    int i, k, imax, nbits, nzero, fs;
    unsigned char *cend;
    unsigned int b, diff, lastpix;
    const int fsbits = 5, fsmax = 25;
    extern const int nonzero_count[];

    /* The first pixel is stored unencoded, so the input must hold
       at least 4 bytes. Without this a truncated tile reads
       past the buffer; upstream cfitsio added this check to
       fits_rdecomp on 2025-03-03. */
    if (clen < 4) {
        return RCOMP_ERROR_EOB;
    }
    lastpix = ((unsigned int)c[0] << 24) | ((unsigned int)c[1] << 16)
              | ((unsigned int)c[2] << 8) | (unsigned int)c[3];
    c += 4;
    cend = c + clen - 4;
    RICE_DECODE(unsigned int);
}

/*---------------------------------------------------------------------------*/

int
rdecomp_short(
    unsigned char *c,       /* input buffer */
    int clen,               /* length of input */
    unsigned short array[], /* output array */
    int nx,                 /* number of output pixels */
    int nblock)             /* coding block size */
{
    int i, k, imax, nbits, nzero, fs;
    unsigned char *cend;
    unsigned int b, diff, lastpix;
    const int fsbits = 4, fsmax = 14;
    extern const int nonzero_count[];

    /* The first pixel is stored unencoded, so the input must hold
       at least 2 bytes. Without this a truncated tile reads
       past the buffer; upstream cfitsio added the 4-byte form of
       this check to fits_rdecomp on 2025-03-03. */
    if (clen < 2) {
        return RCOMP_ERROR_EOB;
    }
    lastpix = ((unsigned int)c[0] << 8) | (unsigned int)c[1];
    c += 2;
    cend = c + clen - 2;
    RICE_DECODE(short);
}

/*---------------------------------------------------------------------------*/

int
rdecomp_byte(
    unsigned char *c,      /* input buffer */
    int clen,              /* length of input */
    unsigned char array[], /* output array */
    int nx,                /* number of output pixels */
    int nblock)            /* coding block size */
{
    int i, k, imax, nbits, nzero, fs;
    unsigned char *cend;
    unsigned int b, diff, lastpix;
    const int fsbits = 3, fsmax = 6;
    extern const int nonzero_count[];

    /* The first pixel is stored unencoded, so the input must hold at
       least 1 byte. Without this a truncated tile reads past the
       buffer; upstream cfitsio added the 4-byte form of this check
       to fits_rdecomp on 2025-03-03. */
    if (clen < 1) {
        return RCOMP_ERROR_EOB;
    }
    lastpix = c[0];
    c += 1;
    cend = c + clen - 1;
    RICE_DECODE(unsigned char);
}
