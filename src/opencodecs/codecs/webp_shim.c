/* webp_shim.c: advanced-API WebP encode with thread_level exposed.
 *
 * Every opencodecs WebP encode goes through here, lossy and lossless, so
 * the bytes depend only on the arguments and never on which libwebp entry
 * point was taken. */
#include "webp_shim.h"
#include <stdlib.h>
#include <string.h>
#include <webp/encode.h>
#include <webp/mux.h>


int oc_webp_encode(
    const uint8_t *rgb_buf, int width, int height, int stride,
    int has_alpha, int lossless, float quality,
    int thread_level, int method,
    uint8_t **out_ptr, size_t *out_size)
{
    *out_ptr = NULL;
    *out_size = 0;

    WebPConfig config;
    if (!WebPConfigInit(&config)) {
        return 1;  /* version mismatch */
    }
    /* For lossy encoding quality is the 0-100 quality factor. For lossless
     * encoding libwebp defines it as the compression effort (0 fastest,
     * 100 smallest), which is how imagecodecs passes its level too. */
    config.quality = quality;
    if (lossless) {
        config.lossless = 1;
        /* Keep the RGB values under fully transparent pixels. With the
         * default exact=0 libwebp rewrites them, so a lossless RGBA image
         * would not round-trip. The WebP lossless bitstream stores them
         * exactly (RFC 9649), and imagecodecs sets this flag too. */
        config.exact = 1;
    }
    if (method >= 0 && method <= 6) {
        config.method = method;
    }
    config.thread_level = thread_level ? 1 : 0;

    if (!WebPValidateConfig(&config)) {
        return 1;
    }

    WebPPicture picture;
    if (!WebPPictureInit(&picture)) {
        return 1;
    }
    picture.width = width;
    picture.height = height;
    /* use_argb=1 is required for both lossless AND threaded lossy encode. */
    picture.use_argb = lossless ? 1 : 0;

    int rc;
    if (has_alpha) {
        rc = WebPPictureImportRGBA(&picture, rgb_buf, stride);
    } else {
        rc = WebPPictureImportRGB(&picture, rgb_buf, stride);
    }
    if (!rc) {
        WebPPictureFree(&picture);
        return picture.error_code ? picture.error_code : 1;
    }

    WebPMemoryWriter writer;
    WebPMemoryWriterInit(&writer);
    picture.writer = WebPMemoryWrite;
    picture.custom_ptr = &writer;

    int ok = WebPEncode(&config, &picture);
    int err = picture.error_code;
    WebPPictureFree(&picture);

    if (!ok) {
        WebPMemoryWriterClear(&writer);
        return err ? err : 1;
    }

    /* WebPMemoryWriter owns the buffer via malloc/realloc; transfer
     * ownership to the caller (we don't call WebPMemoryWriterClear). */
    *out_ptr = writer.mem;
    *out_size = writer.size;
    return 0;
}


int oc_webp_encode_anim(
    const uint8_t *buf, int frames, int width, int height, int stride,
    size_t frame_bytes, int has_alpha, int lossless, float quality,
    int thread_level, int method, const int *timestamps,
    uint8_t **out_ptr, size_t *out_size)
{
    *out_ptr = NULL;
    *out_size = 0;

    /* The frame config is the still image's, so frame i of an animation
     * is coded with exactly the settings encode() uses for one image. */
    WebPConfig config;
    if (!WebPConfigInit(&config)) {
        return 1;
    }
    config.quality = quality;
    if (lossless) {
        config.lossless = 1;
        config.exact = 1;
    }
    if (method >= 0 && method <= 6) {
        config.method = method;
    }
    config.thread_level = thread_level ? 1 : 0;
    if (!WebPValidateConfig(&config)) {
        return 1;
    }

    WebPAnimEncoderOptions options;
    if (!WebPAnimEncoderOptionsInit(&options)) {
        return 1;
    }
    WebPAnimEncoder *enc = WebPAnimEncoderNew(width, height, &options);
    if (enc == NULL) {
        return 1;
    }

    int err = 0;
    for (int i = 0; i < frames && !err; i++) {
        WebPPicture picture;
        if (!WebPPictureInit(&picture)) {
            err = 1;
            break;
        }
        picture.width = width;
        picture.height = height;
        picture.use_argb = lossless ? 1 : 0;
        const uint8_t *frame = buf + (size_t)i * frame_bytes;
        int rc = has_alpha ? WebPPictureImportRGBA(&picture, frame, stride)
                           : WebPPictureImportRGB(&picture, frame, stride);
        if (!rc || !WebPAnimEncoderAdd(enc, &picture, timestamps[i],
                                       &config)) {
            err = picture.error_code ? picture.error_code : 1;
        }
        WebPPictureFree(&picture);
    }
    /* A NULL frame closes the animation; its timestamp ends the last
     * frame's duration. */
    if (!err && !WebPAnimEncoderAdd(enc, NULL, timestamps[frames], NULL)) {
        err = 1;
    }
    WebPData data;
    WebPDataInit(&data);
    if (!err && !WebPAnimEncoderAssemble(enc, &data)) {
        err = 1;
    }
    WebPAnimEncoderDelete(enc);
    if (err) {
        WebPDataClear(&data);
        return err;
    }
    /* WebPAnimEncoderAssemble allocates with WebPMalloc (malloc), so
     * oc_webp_free's free() owns it. */
    *out_ptr = (uint8_t *)data.bytes;
    *out_size = data.size;
    return 0;
}


void oc_webp_free(void *ptr)
{
    /* WebPMemoryWriter and WebPAnimEncoderAssemble allocate with malloc;
     * plain free() owns both. */
    free(ptr);
}
