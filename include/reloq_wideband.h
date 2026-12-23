#ifndef RELOQ_WIDEBAND_H
#define RELOQ_WIDEBAND_H

#include "reloq_session.h"

#include <stddef.h>

/* Clean-room split-band wideband renderer for ReLoq C.
 *
 * Preserves classic 11,025 Hz Eloquence below ~5.4 kHz by running a partner
 * core at exactly 11,025 Hz and upsampling it 2x with a symmetric Kaiser-
 * windowed sinc filter. A companion core locked at exactly 22,050 Hz (2x the
 * partner, zero drift) synthesizes all eight oral formants (doubling F6-F8
 * bandwidths) and its frication noise is low-passed at 8 kHz (4th-order
 * Butterworth). The companion's low band is subtracted using the exact same
 * sinc kernel so the two halves meet smoothly at ~5.4 kHz. When the session
 * requests a rate other than 22,050 Hz (e.g. 16, 32, 44.1, 48 kHz), the
 * combined 22,050 Hz stream is resampled with a streaming Kaiser-windowed sinc
 * filter.
 */
struct reloq_wideband;

struct reloq_wideband *reloq_wideband_create(
    const struct reloq_session_config *config);
void reloq_wideband_destroy(struct reloq_wideband *wb);
int reloq_wideband_reset(struct reloq_wideband *wb);
int reloq_wideband_set_source_levels(struct reloq_wideband *wb, long source,
                                     long av, long ah, long af,
                                     unsigned reference_formants);

/* Maximum number of output samples that rendering one frame of at most
 * config->max_frame_samples (at target sample_rate) may produce. */
size_t reloq_wideband_output_capacity(const struct reloq_wideband *wb,
                                      size_t target_frame_cap);

/* Render one frame into out[0..*written-1] at config->sample_rate.
 * Note: out_cap should be at least reloq_wideband_output_capacity(). */
int reloq_wideband_render(struct reloq_wideband *wb,
                          const struct reloq_core_voiced_frame *frame,
                          float *out, size_t out_cap, size_t *written);

/* Drain the crossover and optional resampler filter tails at end of
 * utterance. May be called multiple times until *written == 0. */
int reloq_wideband_flush(struct reloq_wideband *wb, float *out,
                         size_t out_cap, size_t *written);

#endif
