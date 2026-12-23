/* Thin JPEG XR (ITU-T T.832) decode shim over jxrlib's JXRGlue API.
 *
 * jxrlib's decoder is a struct of function pointers created from a
 * WMPStream; its in-memory stream constructor lives in the codec library
 * but not in the installed headers, so it is declared here. The shim keeps
 * all of that out of Cython: open parses the header and reports the pixel
 * layout, copy decodes into a caller buffer, close releases everything.
 */
#include <stdlib.h>
#include <string.h>

#include "jpegxr_shim.h"

/* Without __ANSI__ (it is only defined off Windows) jxrlib's headers use
 * the Windows SDK's legacy SAL annotations such as __in, which come with
 * windows.h. */
#ifdef _WIN32
#include <windows.h>
#endif
#include <JXRGlue.h>

/* The wheels build jxrlib from the copy inside ZEISS's libCZI, faster
 * than upstream (see build_jxrlib in bench/build_codec_libs.sh). It
 * exports its functions under a prefix through its JXRLIB_API macro,
 * declares the memory stream constructor itself, and names the stream
 * type WMPStream. Upstream jxrlib (conda-forge on Windows, distribution
 * packages) has none of that. */
#ifdef JXRLIB_API
#define OC_JXR(name) JXRLIB_API(name)
typedef WMPStream oc_stream;
#else
#define OC_JXR(name) name
typedef struct WMPStream oc_stream;
ERR CreateWS_Memory(struct WMPStream **ppWS, void *pv, size_t cb);
#endif

struct oc_jxr {
    PKImageDecode *decoder;
};

/* Bytes per stored sample of a bit depth, 0 for one with no plain layout. */
static int sample_bytes(int bitdepth)
{
    switch (bitdepth) {
    case BD_8:
        return 1;
    case BD_16:
    case BD_16S:
    case BD_16F:
    case BD_5:
    case BD_565:
        return 2;
    case BD_32:
    case BD_32S:
    case BD_32F:
    case BD_10:
        return 4;
    default:
        return 0;
    }
}

/* Whether jxrlib stays inside the caller's buffer.
 *
 * The buffer is sized from the container's pixel format, but jxrlib writes
 * pixels as the codestream's own header describes them, and never compares
 * the two. A damaged file whose codestream has more channels or wider
 * samples than its container says would be written past the buffer's end.
 *
 * Images with subsampled color as output (YUV 4:2:0 and 4:2:2) are refused:
 * jxrlib halves its tables of output offsets for them, and reads past those
 * when the internal format is not subsampled as well or when the width or
 * height is odd. It takes whatever it finds there for offsets to write to. */
static int layout_agrees(const PKImageDecode *decoder,
                         const PKPixelInfo *pixel)
{
    const CWMImageInfo *image = &decoder->WMP.wmiI;
    const CWMIStrCodecParam *coded = &decoder->WMP.wmiSCP;
    const int bytes = sample_bytes(image->bdBitDepth);
    size_t samples, written;

    /* jxrlib lets the undefined internal format 5 through, with no channel
     * count set. */
    if (coded->cfColorFormat != Y_ONLY && coded->cfColorFormat != YUV_420
        && coded->cfColorFormat != YUV_422 && coded->cfColorFormat != YUV_444
        && coded->cfColorFormat != CMYK && coded->cfColorFormat != NCOMPONENT)
        return 0;
    if (image->cfColorFormat == YUV_420 || image->cfColorFormat == YUV_422)
        return 0;
    if (pixel->bdBitDepth == BD_1)
        return image->bdBitDepth == BD_1 && image->cfColorFormat == Y_ONLY
               && coded->cfColorFormat == Y_ONLY;
    if (bytes == 0 || bytes != sample_bytes(pixel->bdBitDepth))
        return 0;
    samples = pixel->cbitUnit / (8 * bytes);
    switch (image->cfColorFormat) {
    case Y_ONLY:
        written = 1;
        break;
    case YUV_444:
    case NCOMPONENT:
        written = coded->cChannel;
        break;
    case CMYK:
        written = 4;
        break;
    case CF_RGBE:
        /* It is made from three channels, which these need not have. */
        if (coded->cfColorFormat == NCOMPONENT)
            return 0;
        written = 4;
        break;
    case CF_RGB:
        written = 3;
        break;
    default:
        return 0;
    }
    /* Whatever the image says it is, jxrlib then writes every channel. */
    if (coded->cfColorFormat == NCOMPONENT)
        written = coded->cChannel;
    return written <= samples;
}

/* Whether the separately coded alpha plane is one: jxrlib reads its size,
 * bit depth and channel count from its own header too. */
static int alpha_agrees(const PKImageDecode *decoder)
{
    oc_stream *stream = decoder->pStream;
    CWMImageInfo image = decoder->WMP.wmiI;
    CWMIStrCodecParam coded = decoder->WMP.wmiSCP;
    size_t start;
    int ok;

    if (stream->GetPos(stream, &start) < 0
        || stream->SetPos(stream, decoder->WMP.wmiDEMisc.uAlphaOffset) < 0)
        return 0;
    ok = OC_JXR(ImageStrDecGetInfo)(&image, &coded) == ICERR_OK
         && image.cWidth == decoder->WMP.wmiI.cWidth
         && image.cHeight == decoder->WMP.wmiI.cHeight
         && sample_bytes(image.bdBitDepth)
            == sample_bytes(decoder->WMP.wmiI.bdBitDepth)
         && image.cfColorFormat != CF_RGBE
         && coded.cfColorFormat == Y_ONLY;
    return stream->SetPos(stream, start) >= 0 && ok;
}

static unsigned u16(const unsigned char *p)
{
    return p[0] | (unsigned)p[1] << 8;
}

static size_t u32(const unsigned char *p)
{
    return u16(p) | (size_t)u16(p + 2) << 16;
}

/* The tags whose value jxrlib copies out of the file (ReadPropvar). */
static int is_descriptive(unsigned tag)
{
    switch (tag) {
    case 0x010d:                /* document name */
    case 0x010e:                /* image description */
    case 0x010f:                /* camera make */
    case 0x0110:                /* camera model */
    case 0x011d:                /* page name */
    case 0x0129:                /* page number */
    case 0x0131:                /* software */
    case 0x0132:                /* date and time */
    case 0x013b:                /* artist */
    case 0x013c:                /* host computer */
    case 0x4746:                /* rating in stars */
    case 0x4749:                /* rating value */
    case 0x8298:                /* copyright */
    case 0x9c9b:                /* caption */
        return 1;
    default:
        return 0;
    }
}

/* Whether jxrlib can read the container's directory.
 *
 * It copies a text into a block of the declared length plus 2, computed in
 * 32 bits: for the two largest lengths the block has 0 or 1 bytes, and the
 * rest of the file goes into it. It terminates a caption through the pointer
 * it was read into without looking whether reading worked: for a caption
 * with an impossible length the pointer is NULL, and for one of type SHORT
 * it is a number from the file. And it parses entries past the end of the
 * file as well, from whatever its variables held. */
static int directory_readable(const unsigned char *data, size_t size)
{
    enum { BYTE_TYPE = 1, ASCII_TYPE = 2, UNDEFINED_TYPE = 7,
           CAPTION = 0x9c9b };
    size_t at, count;

    if (size < 8 || (at = u32(data + 4)) > size - 2)
        return 0;
    count = u16(data + at);
    for (at += 2; count > 0; count--, at += 12) {
        unsigned tag, type;
        size_t length;
        int is_text;

        if (size - at < 12)
            return 0;
        tag = u16(data + at);
        type = u16(data + at + 2);
        length = u32(data + at + 4);
        is_text = type == BYTE_TYPE || type == ASCII_TYPE
                  || type == UNDEFINED_TYPE;
        if (tag == CAPTION && (length == 0 || !is_text))
            return 0;
        if (is_text && is_descriptive(tag)
            && (length > size || length > 0xffffffffu - 2))
            return 0;
    }
    return 1;
}

int oc_jxr_open(const void *data, size_t size, oc_jxr **handle,
                oc_jxr_info *info)
{
    oc_stream *stream = NULL;
    PKImageDecode *decoder = NULL;
    PKPixelFormatGUID format;
    PKPixelInfo pixel;
    I32 width = 0, height = 0;
    ERR err;
    oc_jxr *h;

    *handle = NULL;
    memset(info, 0, sizeof(*info));
    if (data == NULL || size == 0
        || !directory_readable((const unsigned char *)data, size))
        return OC_JXR_EINVAL;
    err = OC_JXR(CreateWS_Memory)(&stream, (void *)data, size);
    if (err < 0)
        return (int)err;
    err = OC_JXR(PKImageDecode_Create_WMP)(&decoder);
    if (err < 0) {
        stream->Close(&stream);
        return (int)err;
    }
    err = decoder->Initialize(decoder, stream);
    if (err < 0) {
        decoder->Release(&decoder);
        stream->Close(&stream);
        return (int)err;
    }
    /* From here the decoder owns the stream and closes it on Release. */
    decoder->fStreamOwner = 1;

    err = decoder->GetPixelFormat(decoder, &format);
    if (err >= 0)
        err = decoder->GetSize(decoder, &width, &height);
    if (err >= 0) {
        memset(&pixel, 0, sizeof(pixel));
        pixel.pGUIDPixFmt = &format;
        err = OC_JXR(PixelFormatLookup)(&pixel, LOOKUP_FORWARD);
    }
    if (err < 0) {
        decoder->Release(&decoder);
        return (int)err;
    }
    /* As jxrlib's own decoder does: decode the image plus its alpha
     * plane when there is one; left unset, the alpha samples come back
     * as whatever the buffer held. */
    decoder->WMP.wmiSCP.uAlphaMode = decoder->WMP.bHasAlpha ? 2 : 0;
    if (width <= 0 || height <= 0) {
        decoder->Release(&decoder);
        return OC_JXR_EINVAL;
    }
    /* Every 16 x 16 macroblock takes at least one bit, for its DC level.
     * jxrlib does not stop at the end of the data, so an image size that
     * the stream cannot hold would be decoded from nothing, for minutes. */
    if ((((size_t)width + 15) / 16) * (((size_t)height + 15) / 16) / 8 > size) {
        decoder->Release(&decoder);
        return OC_JXR_ESIZE;
    }
    if (!layout_agrees(decoder, &pixel)
        || (decoder->WMP.bHasAlpha && !alpha_agrees(decoder))) {
        decoder->Release(&decoder);
        return OC_JXR_ELAYOUT;
    }
    h = (oc_jxr *)malloc(sizeof(*h));
    if (h == NULL) {
        decoder->Release(&decoder);
        return OC_JXR_ENOMEM;
    }
    h->decoder = decoder;
    info->width = (int)width;
    info->height = (int)height;
    info->channels = (int)pixel.cChannel;
    info->bitdepth = (int)pixel.bdBitDepth;
    info->bits_per_pixel = (int)pixel.cbitUnit;
    info->has_alpha = (pixel.grBit & PK_pixfmtHasAlpha) != 0;
    info->bgr = (pixel.grBit & PK_pixfmtBGR) != 0;
    *handle = h;
    return 0;
}

int oc_jxr_copy(oc_jxr *handle, void *out, size_t stride)
{
    PKRect rect;
    PKImageDecode *decoder;
    I32 width = 0, height = 0;
    ERR err;

    if (handle == NULL || out == NULL)
        return OC_JXR_EINVAL;
    decoder = handle->decoder;
    err = decoder->GetSize(decoder, &width, &height);
    if (err < 0)
        return (int)err;
    rect.X = 0;
    rect.Y = 0;
    rect.Width = width;
    rect.Height = height;
    err = decoder->Copy(decoder, &rect, (U8 *)out, (U32)stride);
    return err < 0 ? (int)err : 0;
}

void oc_jxr_close(oc_jxr *handle)
{
    if (handle == NULL)
        return;
    if (handle->decoder != NULL)
        handle->decoder->Release(&handle->decoder);
    free(handle);
}
