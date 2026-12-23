# Minimal Cython declarations for libwebp.

from libc.stdint cimport uint8_t
from libc.stddef cimport size_t

cdef extern from 'webp/encode.h' nogil:
    size_t WebPEncodeRGB(
        const uint8_t* rgb, int width, int height, int stride,
        float quality_factor, uint8_t** output,
    )
    size_t WebPEncodeRGBA(
        const uint8_t* rgba, int width, int height, int stride,
        float quality_factor, uint8_t** output,
    )
    size_t WebPEncodeLosslessRGB(
        const uint8_t* rgb, int width, int height, int stride,
        uint8_t** output,
    )
    size_t WebPEncodeLosslessRGBA(
        const uint8_t* rgba, int width, int height, int stride,
        uint8_t** output,
    )
    void WebPFree(void* ptr)
    int WebPGetEncoderVersion()

cdef extern from 'webp/decode.h' nogil:
    int WebPGetInfo(
        const uint8_t* data, size_t data_size,
        int* width, int* height,
    )

    uint8_t* WebPDecodeRGB(
        const uint8_t* data, size_t data_size,
        int* width, int* height,
    )
    uint8_t* WebPDecodeRGBA(
        const uint8_t* data, size_t data_size,
        int* width, int* height,
    )

    # ``Into`` variants — decode straight into a caller-provided
    # buffer (e.g. a numpy array). Saves one malloc + memcpy vs
    # the malloc-returning variants above.
    uint8_t* WebPDecodeRGBInto(
        const uint8_t* data, size_t data_size,
        uint8_t* output_buffer, size_t output_buffer_size,
        int output_stride,
    )
    uint8_t* WebPDecodeRGBAInto(
        const uint8_t* data, size_t data_size,
        uint8_t* output_buffer, size_t output_buffer_size,
        int output_stride,
    )

    # Need richer feature info to know if alpha is present.
    ctypedef struct WebPBitstreamFeatures:
        int width
        int height
        int has_alpha
        int has_animation
        int format
        unsigned int[5] pad

    ctypedef enum VP8StatusCode:
        VP8_STATUS_OK
        VP8_STATUS_OUT_OF_MEMORY
        VP8_STATUS_INVALID_PARAM
        VP8_STATUS_BITSTREAM_ERROR
        VP8_STATUS_UNSUPPORTED_FEATURE
        VP8_STATUS_SUSPENDED
        VP8_STATUS_USER_ABORT
        VP8_STATUS_NOT_ENOUGH_DATA

    VP8StatusCode WebPGetFeatures(
        const uint8_t* data, size_t data_size,
        WebPBitstreamFeatures* features,
    )


# opencodecs shim — advanced encode API behind a single C function.
cdef extern from "webp_shim.h" nogil:
    int oc_webp_encode(
        const uint8_t* rgb_buf, int width, int height, int stride,
        int has_alpha, int lossless, float quality,
        int thread_level, int method,
        uint8_t** out_ptr, size_t* out_size,
    )
    int oc_webp_encode_anim(
        const uint8_t* buf, int frames, int width, int height, int stride,
        size_t frame_bytes, int has_alpha, int lossless, float quality,
        int thread_level, int method, const int* timestamps,
        uint8_t** out_ptr, size_t* out_size,
    )
    void oc_webp_free(void* ptr)


cdef extern from 'webp/demux.h' nogil:
    # Animated WebP. The frames are stored as sub-rectangles with
    # disposal and blending rules, so a frame genuinely depends on the
    # ones before it: WebPAnimDecoderGetNext hands back a fully
    # reconstructed CANVAS and only moves forward, with Reset to
    # rewind. That is why webp gets multi_frame and streaming_decode
    # but not chunked, the same shape as GIF.
    ctypedef struct WebPData:
        const uint8_t* bytes
        size_t size

    ctypedef struct WebPDemuxer:
        pass

    ctypedef enum WebPFormatFeature:
        WEBP_FF_CANVAS_WIDTH
        WEBP_FF_CANVAS_HEIGHT
        WEBP_FF_FRAME_COUNT

    WebPDemuxer* WebPDemux(const WebPData*)
    void WebPDemuxDelete(WebPDemuxer*)
    unsigned int WebPDemuxGetI(const WebPDemuxer*, WebPFormatFeature)

    ctypedef struct WebPAnimInfo:
        unsigned int canvas_width
        unsigned int canvas_height
        unsigned int loop_count
        unsigned int bgcolor
        unsigned int frame_count

    ctypedef struct WebPAnimDecoderOptions:
        int color_mode
        int use_threads

    ctypedef struct WebPAnimDecoder:
        pass

    # The public names are `static inline` wrappers in demux.h that add
    # the ABI version; declaring them here lets the C compiler resolve
    # them from the header rather than hardcoding a version constant
    # that would then silently drift from the linked library.
    int WebPAnimDecoderOptionsInit(WebPAnimDecoderOptions*)
    WebPAnimDecoder* WebPAnimDecoderNew(
        const WebPData*, const WebPAnimDecoderOptions*)
    int WebPAnimDecoderGetInfo(const WebPAnimDecoder*, WebPAnimInfo*)
    int WebPAnimDecoderHasMoreFrames(const WebPAnimDecoder*)
    int WebPAnimDecoderGetNext(WebPAnimDecoder*, uint8_t** buf, int* timestamp)
    void WebPAnimDecoderReset(WebPAnimDecoder*)
    void WebPAnimDecoderDelete(WebPAnimDecoder*)

    int MODE_RGBA
