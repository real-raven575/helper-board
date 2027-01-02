// The bridge between Helper Board and whisper.cpp: load a model, turn 16 kHz mono audio into text, free the model.
// Text comes back as UTF-8 bytes (Java's own string call can't take every character, like emoji).
#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "whisper.h"

static int cmpf(const void *x, const void *y) { float a = *(const float *) x, b = *(const float *) y; return a < b ? -1 : a > b; }

// Quiet stretches of a second or more between the first and last sound, as [start, end) in hundredths of a second.
// "Quiet" = a 20 ms slice under a tenth of the loud end of this take (its 95th percentile), so it follows how near
// the phone was held. Checked 01-02 on 22 of raven575's takes against a speech detector: 10 of 10 pauses, 2 extra.
static int quietRuns(const float *a, long n, int *qs, int *qe, int max) {
    const long F = 320; long m = n / F;
    if (m < 3) return 0;
    float *r = malloc(m * sizeof(float)), *s = malloc(m * sizeof(float));
    if (!r || !s) { free(r); free(s); return 0; }
    for (long i = 0; i < m; i++) { double e = 0; for (long k = 0; k < F; k++) e += a[i * F + k] * a[i * F + k]; r[i] = s[i] = sqrtf((float) (e / F)); }
    qsort(s, m, sizeof(float), cmpf);
    float thr = 0.1f * s[(long) (m * 0.95)]; if (thr < 0.004f) thr = 0.004f;
    free(s);
    long f = 0, l = m - 1;
    while (f < m && r[f] <= thr) f++;
    while (l > f && r[l] <= thr) l--;
    int q = 0; long run = -1;
    for (long i = f; i <= l; i++) {
        if (r[i] <= thr) { if (run < 0) run = i; }
        else { if (run >= 0 && (i - run) * 2 >= 100 && q < max) { qs[q] = (int) (run * 2); qe[q] = (int) (i * 2); q++; } run = -1; }
    }
    free(r);
    return q;
}

JNIEXPORT jlong JNICALL
Java_com_herdofhelpers_helperboard_Whisper_nativeInit(JNIEnv *env, jclass cls, jstring path) {
    const char *p = (*env)->GetStringUTFChars(env, path, NULL);
    struct whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    // Word-level timing (DTW) for pause marks: plain token times run each word into the next, so 1 of about 10
    // real pauses got a mark in the 01-01 takes.
    cp.dtw_token_timestamps = true;
    cp.dtw_aheads_preset = WHISPER_AHEADS_BASE_EN;
    struct whisper_context *ctx = whisper_init_from_file_with_params(p, cp);
    (*env)->ReleaseStringUTFChars(env, path, p);
    return (jlong) (intptr_t) ctx;
}

JNIEXPORT void JNICALL
Java_com_herdofhelpers_helperboard_Whisper_nativeFree(JNIEnv *env, jclass cls, jlong handle) {
    if (handle) whisper_free((struct whisper_context *) (intptr_t) handle);
}

JNIEXPORT jbyteArray JNICALL
Java_com_herdofhelpers_helperboard_Whisper_nativeTranscribe(JNIEnv *env, jclass cls, jlong handle, jfloatArray audio,
                                                           jint threads, jstring prompt) {
    struct whisper_context *ctx = (struct whisper_context *) (intptr_t) handle;
    if (!ctx) return NULL;
    struct whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads = threads;
    p.language = "en";
    p.translate = false;
    p.no_context = true;
    p.print_progress = false;
    p.print_realtime = false;
    p.print_special = false;
    p.print_timestamps = false;
    p.suppress_blank = true;
    p.token_timestamps = true;
    const char *pr = prompt ? (*env)->GetStringUTFChars(env, prompt, NULL) : NULL;
    p.initial_prompt = pr;

    jsize n = (*env)->GetArrayLength(env, audio);
    jfloat *a = (*env)->GetFloatArrayElements(env, audio, NULL);
    int qs[64], qe[64], used[64] = {0};
    int nq = quietRuns(a, n, qs, qe, 64);
    int rc = whisper_full(ctx, p, a, n);
    (*env)->ReleaseFloatArrayElements(env, audio, a, JNI_ABORT);
    if (pr) (*env)->ReleaseStringUTFChars(env, prompt, pr);
    if (rc != 0) return NULL;

    // Words, with " …" where you paused a second or more between words (raven575 card "In the typed text" 00:39 UTC
    // 01-01). The Kotlin side drops the marks when Settings > Mark pauses is off.
    int segs = whisper_full_n_segments(ctx);
    size_t cap = 256, len = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;
    buf[0] = 0;
    int64_t prevAt = -1;
    whisper_token eot = whisper_token_eot(ctx);
    for (int i = 0; i < segs; i++) {
        int toks = whisper_full_n_tokens(ctx, i);
        for (int j = 0; j < toks; j++) {
            whisper_token_data d = whisper_full_get_token_data(ctx, i, j);
            if (d.id >= eot) continue;
            const char *t = whisper_full_get_token_text(ctx, i, j);
            size_t tl = strlen(t);
            // A pause: a quiet stretch in the audio that sits (half a second or more of it) between this word's
            // start and the word before it.
            int pause = 0;
            if (t[0] == ' ' && prevAt >= 0 && d.t_dtw - prevAt >= 80)
                for (int k = 0; k < nq && !pause; k++) {
                    if (used[k]) continue;
                    int64_t lo = prevAt > qs[k] ? prevAt : qs[k], hi = d.t_dtw < qe[k] ? d.t_dtw : qe[k];
                    if (hi - lo >= 50) { used[k] = 1; pause = 1; }
                }
            size_t need = len + tl + (pause ? 5 : 0) + 1;
            if (need > cap) { while (cap < need) cap *= 2; char *nb = realloc(buf, cap); if (!nb) { free(buf); return NULL; } buf = nb; }
            if (pause) { memcpy(buf + len, " \xE2\x80\xA6", 4); len += 4; }
            memcpy(buf + len, t, tl); len += tl; buf[len] = 0;
            prevAt = d.t_dtw;
        }
    }
    jbyteArray out = (*env)->NewByteArray(env, (jsize) len);
    (*env)->SetByteArrayRegion(env, out, 0, (jsize) len, (const jbyte *) buf);
    free(buf);
    return out;
}
