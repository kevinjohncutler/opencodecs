/* oc_sync.c: see oc_sync.h. */
#include "oc_sync.h"

#include <stdlib.h>

#ifdef _WIN32
#include <windows.h>

struct oc_sync {
    SRWLOCK lock;
    CONDITION_VARIABLE cond;
};

oc_sync *oc_sync_new(void)
{
    oc_sync *s = (oc_sync *)malloc(sizeof(oc_sync));
    if (s != NULL) {
        InitializeSRWLock(&s->lock);
        InitializeConditionVariable(&s->cond);
    }
    return s;
}

void oc_sync_free(oc_sync *s) { free(s); }
void oc_sync_lock(oc_sync *s) { AcquireSRWLockExclusive(&s->lock); }
void oc_sync_unlock(oc_sync *s) { ReleaseSRWLockExclusive(&s->lock); }
void oc_sync_wait(oc_sync *s)
{
    SleepConditionVariableSRW(&s->cond, &s->lock, INFINITE, 0);
}
void oc_sync_broadcast(oc_sync *s) { WakeAllConditionVariable(&s->cond); }

#else
#include <pthread.h>

struct oc_sync {
    pthread_mutex_t lock;
    pthread_cond_t cond;
};

oc_sync *oc_sync_new(void)
{
    oc_sync *s = (oc_sync *)malloc(sizeof(oc_sync));
    if (s == NULL)
        return NULL;
    if (pthread_mutex_init(&s->lock, NULL)) {
        free(s);
        return NULL;
    }
    if (pthread_cond_init(&s->cond, NULL)) {
        pthread_mutex_destroy(&s->lock);
        free(s);
        return NULL;
    }
    return s;
}

void oc_sync_free(oc_sync *s)
{
    if (s == NULL)
        return;
    pthread_cond_destroy(&s->cond);
    pthread_mutex_destroy(&s->lock);
    free(s);
}

void oc_sync_lock(oc_sync *s) { pthread_mutex_lock(&s->lock); }
void oc_sync_unlock(oc_sync *s) { pthread_mutex_unlock(&s->lock); }
void oc_sync_wait(oc_sync *s) { pthread_cond_wait(&s->cond, &s->lock); }
void oc_sync_broadcast(oc_sync *s) { pthread_cond_broadcast(&s->cond); }
#endif
