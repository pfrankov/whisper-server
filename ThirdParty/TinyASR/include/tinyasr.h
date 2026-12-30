/* Modified for WhisperServer ABI 11. See UPSTREAM. */
/* tinyasr: on-device speech recognition (streaming with pause / end-of-turn detection, or a whole file).
 *
 * WhisperServer supports multilingual sessions and native batch recognition.
 *
 * Audio: mono float, 16 kHz, [-1, 1]. Not thread-safe per object; models can serve several sessions (each call runs
 * on the caller's thread, or on more: see tinyasr_set_threads).
 * Returned strings are UTF-8 JSON owned by the object, valid until its next call.
 * Model files are checked when loaded: a corrupted file, or one for another version, makes tinyasr_load return NULL
 * with the reason; it never crashes. Every function accepts NULL for its object and then does nothing: it returns
 * NULL (pointers), 0 (tinyasr_chunk_ms) or -1 (tinyasr_file_progress). So a failed load needs no special path. */
#ifndef TINYASR_H
#define TINYASR_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct tinyasr_models tinyasr_models;
typedef struct tinyasr_session tinyasr_session;
typedef struct tinyasr_file tinyasr_file;

/* Private WhisperServer ABI 11. Rebuild library and host together. */
uint32_t tinyasr_version(void);

/* Model files from memory (copied): the recognizer (.tzf, int4, uncompressed; with its end-of-turn head, else a
 * sentence ends after 1.6 s of silence) and silero_vad.onnx (v5 or v6). NULL on failure, with the reason in err. */
tinyasr_models *tinyasr_load(const uint8_t *asr, size_t asr_len, const uint8_t *vad, size_t vad_len, char *err,
                             size_t err_len);
/* Same as tinyasr_load, reading directly from disk paths (std builds): streams the .tzf one tensor at a time so the
 * raw file buffer is never held in RAM alongside the packed model. */
tinyasr_models *tinyasr_load_file(const char *asr_path, const char *vad_path, char *err, size_t err_len);
/* Optional paragraph / line-break model (.tpar, uncompressed, copied). Call after tinyasr_load while no session or
 * file is running; NULL disables paragraphing. When loaded, both live sessions and file transcriptions insert "\n" or
 * "\n\n" words (with join=true) at line and paragraph boundaries. Returns 1 on success, 0 on failure (reason in err). */
int tinyasr_set_para(tinyasr_models *m, const uint8_t *para, size_t para_len, char *err, size_t err_len);
int tinyasr_set_para_file(tinyasr_models *m, const char *para_path, char *err, size_t err_len);
void tinyasr_free(tinyasr_models *m);
uint32_t tinyasr_chunk_ms(const tinyasr_models *m); /* 0 for NULL */
/* The model's languages: codes its file names ("en", "uz-Cyrl", ...), in its order; the library knows none of its
 * own. A recognition takes ONE of them: don't join them into a list for tinyasr (that list is for tinylid_detect). Strings valid while the models are loaded; 0 / NULL for NULL or i out of range. */
uint32_t tinyasr_lang_count(const tinyasr_models *m);
const char *tinyasr_lang(const tinyasr_models *m, uint32_t i);

/* Threads. By default every call runs on the thread that makes it. The bigger steps of a pass (matrix products,
 * attention heads, row blocks of a layer) can be split over more threads instead, with the same results to the bit for
 * any number of threads. Two ways, set on the models while no session or file of them is running (simplest: right
 * after tinyasr_load):
 *
 * tinyasr_set_threads(m, n): the library's own n - 1 extra threads (n = 0, 1: none). They start on the first parallel
 *   step, from the thread that makes that call, and inherit its CPU affinity (Linux, Android): pin that thread to the
 *   cores you want and the extra threads follow. Between steps they spin briefly, then sleep: about as long as waking
 *   takes, measured, on x86-64 and wherever all the cores they may run on share one clock (Linux, Android: e.g.
 *   pinned to a phone's big cores, below); elsewhere ~tens of us (a phone core that sleeps lets its clock drop).
 *   Live sessions run the beam search of their re-decodes on the calling thread (its steps are too small to share);
 *   tinyasr_free ends them.
 * tinyasr_set_parallel_for(m, parallel_for, user, n): your own pool runs the tasks; the library starts no thread.
 *   parallel_for(user, count, task, ctx) must call task(ctx, i) for every i in [0, count) - from any threads, in any
 *   order, possibly at the same time - and return when all have finished. It may be called from any thread, also from
 *   several at once (sessions of the same models on different threads). task must not call back into tinyasr. n: how
 *   many tasks run at once (steps too small to be worth splitting stay on the calling thread). NULL: back to one thread.
 *
 * How many: the cores of the fastest cluster. Steps wait for their slowest task, so mixing big and little cores (or two
 * clusters) is often slower than the big ones alone. Measured: Snapdragon 8 Elite, 2 threads on its 2 prime cores:
 * ~1.5x (more threads: no faster); Apple M5 Pro, 4 threads: ~2x on files, ~1.7x streaming. Builds without std: one
 * thread, both functions do nothing.
 *
 * Android: pin the thread that calls tinyasr to the big cores (cpu_capacity close to the largest), then give that many
 * threads. Call this on that thread before the first session / file call:
 *
 *     #define _GNU_SOURCE
 *     #include <sched.h>
 *     #include <stdio.h>
 *     static int pin_to_big_cores(void) {           // returns the number of big cores (0: unknown, nothing pinned)
 *         int cap[CPU_SETSIZE], n = 0, max = 0, big = 0;
 *         for (; n < CPU_SETSIZE; n++) {
 *             char path[64];
 *             snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", n);
 *             FILE *f = fopen(path, "r");
 *             if (f == NULL) break;
 *             if (fscanf(f, "%d", &cap[n]) != 1) cap[n] = 0;
 *             fclose(f);
 *             if (cap[n] > max) max = cap[n];
 *         }
 *         cpu_set_t set;
 *         CPU_ZERO(&set);
 *         for (int i = 0; i < n; i++) if (max > 0 && cap[i] * 10 >= max * 9) { CPU_SET(i, &set); big++; }
 *         if (big > 0) sched_setaffinity(0, sizeof set, &set);
 *         return big;
 *     }
 *     ...
 *     int big = pin_to_big_cores();               // on the thread that will call tinyasr
 *     tinyasr_set_threads(m, big > 0 ? big : 1);  // then sessions / files as usual, from this thread
 *
 * Apple (iOS, macOS): run the calls on a thread or queue of high QoS (user-initiated or user-interactive), and either
 * tinyasr_set_threads(m, P) with P = sysctlbyname("hw.perflevel0.physicalcpu") (the performance cores), or GCD, whose
 * dispatch_apply_f has exactly the task signature:
 *
 *     #include <dispatch/dispatch.h>
 *     static void gcd_parallel_for(void *user, size_t n, tinyasr_task task, void *ctx) {
 *         dispatch_apply_f(n, DISPATCH_APPLY_AUTO, ctx, task);   // returns when all n have run
 *     }
 *     ...
 *     tinyasr_set_parallel_for(m, gcd_parallel_for, NULL, P);
 *
 * With the built-in threads, one parallel step of the models runs at a time: a session on another thread that reaches
 * a step meanwhile runs that step on its own thread (correct, just not split). */
typedef void (*tinyasr_task)(void *ctx, size_t i);
typedef void (*tinyasr_parallel_for)(void *user, size_t n, tinyasr_task task, void *ctx);
void tinyasr_set_threads(tinyasr_models *m, uint32_t threads);
void tinyasr_set_parallel_for(tinyasr_models *m, tinyasr_parallel_for parallel_for, void *user, uint32_t threads);

/* Live recognition uses a comma-separated language set. Unknown entries are
 * ignored. An empty selection uses all languages in this model. The initial
 * code sets the first streaming pass and may be NULL. A single code is fixed.
 * clock: monotonic seconds, or NULL. beam: beam width of the full-context passes (0: the default, 4; 1: greedy,
 * fastest; streaming text is always greedy). push / finish return a JSON array of events:
 *   {"type":"commit","words":[{"text":"Hello,","start":0.52,"end":0.9}, ...]}   final words, appended
 *   {"type":"replace","words":[...]}   at finish when tinypar is set: replaces all committed words of the session with full-context paragraphs
 *   {"type":"partial","open":[...],"tail":[...]}   words not final yet (replace the previous partial); in a pause the
 *                                                  end-of-turn head says the speaker goes on after, the last ends "..."
 *   {"type":"language","lang":"ru"}   new language selected for the open utterance
 *   {"type":"eou","at":3.1,"p":0.93}   the end-of-turn head at a pause (> 0.5: the sentence ends); also at finish when
 *                                      the last sentence is open: <= 0.5, its last word ends "..." (cut off mid-thought)
 */
/* NULL if m is NULL. */
tinyasr_session *tinyasr_session_new(const tinyasr_models *m, const char *langs, const char *initial,
                                     double (*clock)(void), uint32_t beam, int low_cpu);
const char *tinyasr_session_push(tinyasr_session *s, const float *pcm, size_t n);
const char *tinyasr_session_finish(tinyasr_session *s);
const char *tinyasr_session_lang(const tinyasr_session *s); /* the model's code for the session's language (valid while the models are loaded) */
void tinyasr_session_free(tinyasr_session *s);

/* Copies the entire input. Language selection and beam follow the live API.
 * Each call to next yields one JSON array of final words, or NULL at EOF. */
tinyasr_file *tinyasr_file_new(const tinyasr_models *m, const float *pcm, size_t n, const char *langs, uint32_t beam);
const char *tinyasr_file_lang(const tinyasr_file *f);
const char *tinyasr_file_next(tinyasr_file *f);
float tinyasr_file_progress(const tinyasr_file *f); /* 0..1, -1 for NULL */
void tinyasr_file_free(tinyasr_file *f);

/* WhisperServer file extensions. Each engine is used serially. begin starts a private
 * recording, next borrows PCM only for this call, and clear releases the vocabulary.
 * Pass the same PCM and total length on each file stream call. "consumed" is
 * the absolute end of committed audio. In mixed mode pass only the unprocessed
 * suffix, which is the time origin for that language probe. The synchronous
 * callback uses two units per sample of audio for both profiles. Nonzero cancels.
 * next returns NULL on success. Each emit borrows one UTF-8 segment and its words
 * until the callback returns. Copy what you need and return zero to continue.
 * On cancellation or an error discard partial output and restart with begin. */
typedef struct tinyasr_batch tinyasr_batch;
typedef enum { TINYASR_QUALITY, TINYASR_FAST } tinyasr_profile;
/* The half-open [from, to) interval indexes bytes in the row's UTF-8 text.
 * Row and word start/end are seconds relative to the supplied PCM. */
typedef struct { size_t from, to; double start, end; } tinyasr_word_timing;
typedef struct {
    const uint8_t *bytes;
    size_t length;
    double start, end;
    const tinyasr_word_timing *words;
    size_t count;
} tinyasr_text_row;
/* Cumulative encoder and decoder seconds when begin requests CUDA timing. */
typedef struct { double encoder, greedy, review; } tinyasr_timing;
tinyasr_timing tinyasr_batch_timing(const tinyasr_batch *batch);
typedef enum { TINYASR_FILE, TINYASR_STREAM, TINYASR_LANGUAGE } tinyasr_delivery;
int32_t tinyasr_unspaced(const char *language);
const char *tinyasr_catalog(void);
int32_t tinyasr_accepts_vocabulary(const char *terms);
const char *tinyasr_probe_language(const tinyasr_models *m, const float *pcm, size_t n);
int32_t tinyasr_unpack(const uint8_t *gzip, size_t bytes, uint8_t *out, size_t expected);
tinyasr_batch *tinyasr_batch_new(const uint8_t *asr, size_t asr_len, const char *language, const char *backend,
                                 tinyasr_profile profile, char *error, size_t capacity);
const char *tinyasr_batch_begin(tinyasr_batch *batch, const char *terms, int32_t measure);
const char *tinyasr_batch_backend(const tinyasr_batch *batch);
const char *tinyasr_batch_next(tinyasr_batch *batch, const tinyasr_models *native, const float *pcm, size_t n,
                               tinyasr_delivery delivery, void *context, int32_t (*control)(void *, size_t),
                               int32_t (*emit)(void *, const tinyasr_text_row *), size_t *consumed);
void tinyasr_batch_clear(tinyasr_batch *batch);
void tinyasr_batch_free(tinyasr_batch *batch);

/* Local speaker analysis. Inputs are not retained. step returns 0 for another batch,
 * 1 when finished and -1 on error. No speaker identity crosses recordings. */
typedef struct tinyasr_speakers tinyasr_speakers;
tinyasr_speakers *tinyasr_speakers_new(const uint8_t *seg, size_t seg_len, const uint8_t *voice, size_t voice_len);
int32_t tinyasr_speakers_begin(tinyasr_speakers *s, size_t samples);
int32_t tinyasr_speakers_enroll(tinyasr_speakers *s, const float *pcm, size_t n);
int32_t tinyasr_speakers_step(tinyasr_speakers *s, const float *pcm, size_t n);
const char *tinyasr_speakers_finish(tinyasr_speakers *s);
/* Live only. Use a separate engine per session. Pass up to 4096 samples or finish with no input.
 * Returns borrowed JSON turns, an empty string before the next analysis, or NULL on failure.
 * Retains the current overlap and completed observations until the engine is freed. */
const char *tinyasr_speakers_live(tinyasr_speakers *s, const float *pcm, size_t n, int32_t finish);
void tinyasr_speakers_free(tinyasr_speakers *s);

#ifdef __cplusplus
}
#endif
#endif
