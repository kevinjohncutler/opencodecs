/* oc_sync.h: a mutex and condition variable, POSIX or Win32.
 *
 * In its own translation unit so <windows.h> never meets jpeglib.h, whose
 * `boolean` it would redefine. */
#ifndef OC_SYNC_H
#define OC_SYNC_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct oc_sync oc_sync;

oc_sync *oc_sync_new(void);
void oc_sync_free(oc_sync *s);
void oc_sync_lock(oc_sync *s);
void oc_sync_unlock(oc_sync *s);
void oc_sync_wait(oc_sync *s);        /* with the lock held */
void oc_sync_broadcast(oc_sync *s);   /* with the lock held */

#ifdef __cplusplus
}
#endif

#endif
