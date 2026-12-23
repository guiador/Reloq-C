#include "reloq_wideband.h"
#include "reloq_core_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define RELOQ_WB_PI 3.14159265358979323846
#define RELOQ_WB_PARTNER_RATE 11025.0f
#define RELOQ_WB_COMP_RATE 22050.0f
#define RELOQ_WB_HALF_22K 96
#define RELOQ_WB_SPAN_22K (2 * RELOQ_WB_HALF_22K)
#define RELOQ_WB_KERNEL_22K (RELOQ_WB_SPAN_22K + 1)
#define RELOQ_WB_RS_HALF 32
#define RELOQ_WB_RS_TAPS (2 * RELOQ_WB_RS_HALF)
#define RELOQ_WB_RS_PHASES 256
#define RELOQ_WB_MAX_CHUNK 4096

/* Two cascaded Direct-Form-II transposed biquads (4th-order Butterworth LP). */
struct wb_butter4 {
    int active;
    double b0[2];
    double a1[2];
    double a2[2];
    double z1[2];
    double z2[2];
};

struct wb_resampler {
    int active;
    double in_rate;
    double out_rate;
    double step;        /* input samples per output sample */
    double phase;       /* fractional position in input line relative to 0 */
    int reach;          /* half-span in input samples */
    double weights[RELOQ_WB_RS_PHASES + 1][RELOQ_WB_RS_TAPS];
    float *hist;
    size_t hist_len;
};

struct reloq_wideband {
    struct reloq_session_config config;
    struct reloq_core_voiced_frame_state partner;
    struct reloq_core_voiced_frame_state comp;
    unsigned ref_formants;
    float top_gain;
    float voiced_gain;
    float edge_hz;
    float lp_w[RELOQ_WB_KERNEL_22K];
    struct wb_butter4 noise_lp;
    struct wb_resampler rs;

    /* Scratch & streaming delay lines */
    float *p_out;
    float *p_raw_af;
    float *p_scratch;
    uint8_t *p_mask;
    size_t p_cap;

    float *c_out;
    float *c_body;
    float *c_raw_af;
    float *c_scratch;
    uint8_t *c_mask;
    size_t c_cap;

    float *p22_line;    /* length >= RELOQ_WB_SPAN_22K + c_cap */
    float *c22_line;    /* length >= RELOQ_WB_SPAN_22K + c_cap */
    float *mix22;       /* length >= c_cap */
    size_t line_cap;    /* extra samples beyond RELOQ_WB_SPAN_22K */
};

static double bessel_i0(double x)
{
    double sum = 1.0;
    double term = 1.0;
    double y = 0.25 * x * x;
    for (int k = 1; k < 64; ++k) {
        term *= y / ((double)k * (double)k);
        sum += term;
        if (term <= sum * 1e-13)
            break;
    }
    return sum;
}

static void design_crossover_lp(float lp_w[RELOQ_WB_KERNEL_22K])
{
    double raw[RELOQ_WB_KERNEL_22K];
    double fc = 0.98 * (double)(RELOQ_WB_PARTNER_RATE * 0.5f) /
                (double)RELOQ_WB_COMP_RATE;
    const double beta = 8.0;
    double denom = bessel_i0(beta);
    double sum_even = 0.0;
    double sum_odd = 0.0;

    for (int k = 0; k < RELOQ_WB_KERNEL_22K; ++k) {
        double t = (double)(k - RELOQ_WB_HALF_22K);
        double sinc = (t == 0.0)
                          ? 2.0 * fc
                          : sin(2.0 * RELOQ_WB_PI * fc * t) / (RELOQ_WB_PI * t);
        double r = t / (double)RELOQ_WB_HALF_22K;
        double arg = 1.0 - r * r;
        double win = (arg > 0.0) ? bessel_i0(beta * sqrt(arg)) / denom : 0.0;
        raw[k] = sinc * win;
        if ((k & 1) == 0)
            sum_even += raw[k];
        else
            sum_odd += raw[k];
    }

    /* Normalize even and odd polyphase subsets separately to 0.5 so that:
     *   - sum(lp_w) == 1.0 identically (exact DC cancellation in HP path)
     *   - 2 * sum(even) == 1.0 and 2 * sum(odd) == 1.0 (zero 2x ripple) */
    for (int k = 0; k < RELOQ_WB_KERNEL_22K; ++k) {
        double s = ((k & 1) == 0) ? sum_even : sum_odd;
        lp_w[k] = (float)(0.5 * raw[k] / s);
    }
}

static void design_butter4_lp(struct wb_butter4 *f, double rate, double edge_hz)
{
    static const double inv_2q[2] = { 0.9238795325112867, 0.3826834323650898 };
    memset(f, 0, sizeof *f);
    if (edge_hz <= 0.0 || 2.0 * edge_hz >= rate)
        return;
    double w0 = 2.0 * RELOQ_WB_PI * edge_hz / rate;
    double c = cos(w0);
    double s = sin(w0);
    for (int k = 0; k < 2; ++k) {
        double alpha = s * inv_2q[k];
        double a0 = 1.0 + alpha;
        f->b0[k] = (0.5 * (1.0 - c)) / a0;
        f->a1[k] = (-2.0 * c) / a0;
        f->a2[k] = (1.0 - alpha) / a0;
    }
    f->active = 1;
}

static float butter4_sample(struct wb_butter4 *f, float x_in)
{
    double x = (double)x_in;
    for (int k = 0; k < 2; ++k) {
        double b0 = f->b0[k];
        double y = b0 * x + f->z1[k];
        f->z1[k] = (2.0 * b0) * x - f->a1[k] * y + f->z2[k];
        f->z2[k] = b0 * x - f->a2[k] * y;
        x = y;
    }
    return (float)x;
}

static int init_resampler(struct wb_resampler *rs, double in_rate,
                          double out_rate)
{
    memset(rs, 0, sizeof *rs);
    if (fabs(out_rate - in_rate) < 0.5)
        return 0;
    rs->active = 1;
    rs->in_rate = in_rate;
    rs->out_rate = out_rate;
    rs->step = in_rate / out_rate;
    rs->reach = RELOQ_WB_RS_HALF;

    /* For downsampling (out_rate < in_rate), scale cutoff below output Nyquist. */
    double ratio = (out_rate < in_rate) ? (out_rate / in_rate) : 1.0;
    double fc = 0.475 * ratio; /* 0.95 * min(in, out)/2 / in */
    const double beta = 8.0;
    double denom = bessel_i0(beta);

    for (int p = 0; p <= RELOQ_WB_RS_PHASES; ++p) {
        double frac = (double)p / (double)RELOQ_WB_RS_PHASES;
        double sum = 0.0;
        for (int j = 0; j < RELOQ_WB_RS_TAPS; ++j) {
            double t = (double)(j - (RELOQ_WB_RS_HALF - 1)) - frac;
            double sinc = (t == 0.0)
                              ? 2.0 * fc
                              : sin(2.0 * RELOQ_WB_PI * fc * t) /
                                    (RELOQ_WB_PI * t);
            double r = t / (double)RELOQ_WB_RS_HALF;
            double arg = 1.0 - r * r;
            double win = (arg > 0.0) ? bessel_i0(beta * sqrt(arg)) / denom : 0.0;
            double w = sinc * win;
            rs->weights[p][j] = w;
            sum += w;
        }
        if (sum > 0.0) {
            for (int j = 0; j < RELOQ_WB_RS_TAPS; ++j)
                rs->weights[p][j] /= sum;
        }
    }

    rs->hist_len = RELOQ_WB_RS_TAPS;
    rs->hist = calloc(rs->hist_len, sizeof(float));
    if (!rs->hist)
        return -1;
    rs->phase = (double)RELOQ_WB_RS_HALF;
    return 0;
}

static void reset_resampler(struct wb_resampler *rs)
{
    if (!rs->active)
        return;
    memset(rs->hist, 0, rs->hist_len * sizeof(float));
    rs->phase = (double)RELOQ_WB_RS_HALF;
}

static void free_resampler(struct wb_resampler *rs)
{
    free(rs->hist);
    memset(rs, 0, sizeof *rs);
}

static size_t resampler_max_out(const struct wb_resampler *rs, size_t in_count)
{
    if (!rs->active)
        return in_count;
    return (size_t)ceil((double)in_count * (rs->out_rate / rs->in_rate)) + 8u;
}

static int run_resampler(struct wb_resampler *rs, const float *in,
                         size_t in_count, float *out, size_t out_cap,
                         size_t *written)
{
    if (!rs->active) {
        if (in_count > out_cap)
            return -1;
        if (in_count)
            memcpy(out, in, in_count * sizeof(float));
        *written = in_count;
        return 0;
    }

    size_t total = rs->hist_len + in_count;
    float *buf = malloc(total * sizeof(float));
    if (!buf)
        return -1;
    memcpy(buf, rs->hist, rs->hist_len * sizeof(float));
    if (in_count)
        memcpy(buf + rs->hist_len, in, in_count * sizeof(float));

    double limit = (double)in_count + (double)RELOQ_WB_RS_HALF;
    size_t count = 0;
    double pos = rs->phase;
    while (pos < limit) {
        int i0 = (int)floor(pos);
        double frac = pos - (double)i0;
        double pf = frac * (double)RELOQ_WB_RS_PHASES;
        int p0 = (int)pf;
        double alpha = pf - (double)p0;
        if (p0 >= RELOQ_WB_RS_PHASES) {
            p0 = RELOQ_WB_RS_PHASES - 1;
            alpha = 1.0;
        }
        /* Window spans input indices [i0 - (HALF - 1) .. i0 + HALF] relative to
         * buf[hist_len - HALF], i.e. buf[base + j] for j in [0..RS_TAPS-1]. */
        size_t base = (size_t)((int)rs->hist_len - RELOQ_WB_RS_HALF + i0 -
                               (RELOQ_WB_RS_HALF - 1));
        if (base + RELOQ_WB_RS_TAPS > total)
            break;
        if (count >= out_cap) {
            free(buf);
            return -1;
        }
        double acc = 0.0;
        const double *w0 = rs->weights[p0];
        const double *w1 = rs->weights[p0 + 1];
        for (int j = 0; j < RELOQ_WB_RS_TAPS; ++j) {
            double w = w0[j] + (w1[j] - w0[j]) * alpha;
            acc += w * (double)buf[base + (size_t)j];
        }
        out[count++] = (float)acc;
        pos += rs->step;
    }

    rs->phase = pos - (double)in_count;
    memcpy(rs->hist, buf + total - rs->hist_len, rs->hist_len * sizeof(float));
    free(buf);
    *written = count;
    return 0;
}

static float env_db_gain(const char *name, float default_db)
{
    const char *s = getenv(name);
    double db = (double)default_db;
    if (s && *s) {
        char *end = NULL;
        double v = strtod(s, &end);
        if (end != s && isfinite(v) && v >= -40.0 && v <= 30.0)
            db = v;
    }
    return (float)pow(10.0, db / 20.0);
}

static float env_edge_hz(const char *name, float default_hz)
{
    const char *s = getenv(name);
    if (s && *s) {
        char *end = NULL;
        double v = strtod(s, &end);
        if (end != s && isfinite(v) && v >= 0.0 && v < 11025.0)
            return (float)v;
    }
    return default_hz;
}

static void free_scratch(struct reloq_wideband *wb)
{
    free(wb->p_out);
    free(wb->p_raw_af);
    free(wb->p_scratch);
    free(wb->p_mask);
    free(wb->c_out);
    free(wb->c_body);
    free(wb->c_raw_af);
    free(wb->c_scratch);
    free(wb->c_mask);
    free(wb->p22_line);
    free(wb->c22_line);
    free(wb->mix22);
    wb->p_out = wb->p_raw_af = wb->p_scratch = NULL;
    wb->p_mask = NULL;
    wb->c_out = wb->c_body = wb->c_raw_af = wb->c_scratch = NULL;
    wb->c_mask = NULL;
    wb->p22_line = wb->c22_line = wb->mix22 = NULL;
    wb->p_cap = wb->c_cap = wb->line_cap = 0;
}

static int ensure_scratch(struct reloq_wideband *wb, size_t n_partner,
                          size_t n_comp)
{
    if (n_partner > wb->p_cap) {
        float *po = malloc(n_partner * sizeof(float));
        float *pr = malloc(n_partner * sizeof(float));
        float *ps = malloc(n_partner * sizeof(float));
        uint8_t *pm = malloc(n_partner);
        if (!po || !pr || !ps || !pm) {
            free(po);
            free(pr);
            free(ps);
            free(pm);
            return -1;
        }
        free(wb->p_out);
        free(wb->p_raw_af);
        free(wb->p_scratch);
        free(wb->p_mask);
        wb->p_out = po;
        wb->p_raw_af = pr;
        wb->p_scratch = ps;
        wb->p_mask = pm;
        wb->p_cap = n_partner;
    }

    if (n_comp > wb->c_cap) {
        float *co = malloc(n_comp * sizeof(float));
        float *cb = malloc(n_comp * sizeof(float));
        float *cr = malloc(n_comp * sizeof(float));
        float *cs = malloc(n_comp * sizeof(float));
        uint8_t *cm = malloc(n_comp);
        if (!co || !cb || !cr || !cs || !cm) {
            free(co);
            free(cb);
            free(cr);
            free(cs);
            free(cm);
            return -1;
        }
        free(wb->c_out);
        free(wb->c_body);
        free(wb->c_raw_af);
        free(wb->c_scratch);
        free(wb->c_mask);
        wb->c_out = co;
        wb->c_body = cb;
        wb->c_raw_af = cr;
        wb->c_scratch = cs;
        wb->c_mask = cm;
        wb->c_cap = n_comp;
    }

    if (n_comp > wb->line_cap) {
        size_t full_len = (size_t)RELOQ_WB_SPAN_22K + n_comp;
        float *p22 = calloc(full_len, sizeof(float));
        float *c22 = calloc(full_len, sizeof(float));
        float *mix = malloc(n_comp * sizeof(float));
        if (!p22 || !c22 || !mix) {
            free(p22);
            free(c22);
            free(mix);
            return -1;
        }
        if (wb->p22_line)
            memcpy(p22, wb->p22_line,
                   (size_t)RELOQ_WB_SPAN_22K * sizeof(float));
        if (wb->c22_line)
            memcpy(c22, wb->c22_line,
                   (size_t)RELOQ_WB_SPAN_22K * sizeof(float));
        free(wb->p22_line);
        free(wb->c22_line);
        free(wb->mix22);
        wb->p22_line = p22;
        wb->c22_line = c22;
        wb->mix22 = mix;
        wb->line_cap = n_comp;
    }

    return 0;
}

static int init_core_pair(struct reloq_wideband *wb)
{
    const struct reloq_session_config *c = &wb->config;
    if (reloq_core_voiced_frame_initialize(
            &wb->partner, RELOQ_WB_PARTNER_RATE, c->initial_seed,
            c->source_offset, c->ah_trim, c->af_trim) ||
        reloq_core_voiced_frame_set_av_trim(&wb->partner, c->av_trim) ||
        reloq_core_noise_frame_set_duration_scale(&wb->partner.noise,
                                                  c->duration_scale))
        return -1;
    if (reloq_core_voiced_frame_initialize(
            &wb->comp, RELOQ_WB_COMP_RATE, c->initial_seed,
            c->source_offset, c->ah_trim, c->af_trim) ||
        reloq_core_voiced_frame_set_av_trim(&wb->comp, c->av_trim) ||
        reloq_core_noise_frame_set_duration_scale(&wb->comp.noise,
                                                  c->duration_scale))
        return -1;
    wb->partner.glottal_reference_rate = 0.0f;
    wb->partner.frication_reference_rate = 0.0f;
    wb->partner.reference_formants = 0;
    wb->comp.glottal_reference_rate = 0.0f;
    wb->comp.frication_reference_rate = 0.0f;
    wb->comp.reference_formants = 0;
    wb->ref_formants =
        (c->reference_formants >= 1 && c->reference_formants <= 5)
            ? c->reference_formants
            : 5u;
    return 0;
}

struct reloq_wideband *reloq_wideband_create(
    const struct reloq_session_config *config)
{
    if (!config || !isfinite(config->sample_rate) ||
        config->sample_rate <= RELOQ_WB_PARTNER_RATE ||
        !isfinite(config->duration_scale) || config->duration_scale <= 0.0f)
        return NULL;

    struct reloq_wideband *wb = calloc(1, sizeof *wb);
    if (!wb)
        return NULL;
    wb->config = *config;
    wb->top_gain = env_db_gain("RELOQ_WIDE_TOP", 14.0f);
    wb->voiced_gain = env_db_gain("RELOQ_WIDE_VOICED", 6.0f);
    wb->edge_hz = env_edge_hz("RELOQ_WIDE_EDGE", 8000.0f);

    design_crossover_lp(wb->lp_w);
    design_butter4_lp(&wb->noise_lp, (double)RELOQ_WB_COMP_RATE,
                      (double)wb->edge_hz);
    if (init_resampler(&wb->rs, (double)RELOQ_WB_COMP_RATE,
                       (double)config->sample_rate)) {
        reloq_wideband_destroy(wb);
        return NULL;
    }
    if (ensure_scratch(wb, 512u, 1024u) || init_core_pair(wb)) {
        reloq_wideband_destroy(wb);
        return NULL;
    }
    return wb;
}

void reloq_wideband_destroy(struct reloq_wideband *wb)
{
    if (!wb)
        return;
    free_resampler(&wb->rs);
    free_scratch(wb);
    free(wb);
}

int reloq_wideband_reset(struct reloq_wideband *wb)
{
    if (!wb)
        return -1;
    if (init_core_pair(wb))
        return -1;
    design_butter4_lp(&wb->noise_lp, (double)RELOQ_WB_COMP_RATE,
                      (double)wb->edge_hz);
    reset_resampler(&wb->rs);
    if (wb->p22_line)
        memset(wb->p22_line, 0, (size_t)RELOQ_WB_SPAN_22K * sizeof(float));
    if (wb->c22_line)
        memset(wb->c22_line, 0, (size_t)RELOQ_WB_SPAN_22K * sizeof(float));
    return 0;
}

int reloq_wideband_set_source_levels(struct reloq_wideband *wb, long source,
                                     long av, long ah, long af,
                                     unsigned reference_formants)
{
    if (!wb || source < -120 || source > 120 || av < -120 || av > 120 ||
        ah < -120 || ah > 120 || af < -120 || af > 120 ||
        reference_formants > 8)
        return -1;
    wb->partner.noise.source_offset = source;
    wb->partner.noise.ah_trim = ah;
    wb->partner.noise.af_trim = af;
    wb->partner.av_trim = av;
    wb->comp.noise.source_offset = source;
    wb->comp.noise.ah_trim = ah;
    wb->comp.noise.af_trim = af;
    wb->comp.av_trim = av;
    wb->ref_formants =
        (reference_formants >= 1 && reference_formants <= 5)
            ? reference_formants
            : 5u;
    return 0;
}

size_t reloq_wideband_output_capacity(const struct reloq_wideband *wb,
                                      size_t target_frame_cap)
{
    if (!wb)
        return target_frame_cap;
    size_t max_comp =
        (size_t)ceil((double)target_frame_cap *
                     ((double)RELOQ_WB_COMP_RATE /
                      (double)wb->config.sample_rate)) +
        16u;
    size_t need = resampler_max_out(&wb->rs, max_comp);
    size_t flush_need = resampler_max_out(&wb->rs, RELOQ_WB_SPAN_22K + 64u);
    if (flush_need > need)
        need = flush_need;
    if (target_frame_cap > need)
        need = target_frame_cap;
    return need;
}

static void mix_crossover_block(struct reloq_wideband *wb, size_t n_partner)
{
    size_t n_comp = 2u * n_partner;
    float *p22 = wb->p22_line;
    float *c22 = wb->c22_line;
    const float *lp = wb->lp_w;
    const float top = wb->top_gain;

    /* Zero-stuff partner samples into p22_line right after history. */
    for (size_t i = 0; i < n_partner; ++i) {
        p22[(size_t)RELOQ_WB_SPAN_22K + 2u * i] = wb->p_out[i];
        p22[(size_t)RELOQ_WB_SPAN_22K + 2u * i + 1u] = 0.0f;
    }

    /* Complementary symmetric crossover with identical group delay
     * (RELOQ_WB_HALF_22K = 96 samples at 22,050 Hz). */
    for (size_t m = 0; m < n_comp; ++m) {
        const float *px = p22 + m;
        const float *cx = c22 + m;
        float up = 0.0f;
        float low_c = 0.0f;
        for (int j = 0; j < RELOQ_WB_KERNEL_22K; ++j) {
            float w = lp[j];
            up += w * px[j];
            low_c += w * cx[j];
        }
        up *= 2.0f;
        float high_c = cx[RELOQ_WB_HALF_22K] - low_c;
        wb->mix22[m] = up + top * high_c;
    }

    memmove(p22, p22 + n_comp, (size_t)RELOQ_WB_SPAN_22K * sizeof(float));
    memmove(c22, c22 + n_comp, (size_t)RELOQ_WB_SPAN_22K * sizeof(float));
}

int reloq_wideband_render(struct reloq_wideband *wb,
                          const struct reloq_core_voiced_frame *frame,
                          float *out, size_t out_cap, size_t *written)
{
    if (!wb || !frame || !out || !written)
        return -1;
    *written = 0;

    long n_partner_l = reloq_core_frame_sample_count(
        frame->noise.duration_ms, wb->config.duration_scale,
        wb->partner.noise.clock.samples_per_millisecond);
    if (n_partner_l <= 0)
        return -1;
    size_t n_partner = (size_t)n_partner_l;
    size_t n_comp = 2u * n_partner;

    if (ensure_scratch(wb, n_partner, n_comp))
        return -1;

    /* 1. Partner frame: classic 11,025 Hz capped to <= 5 formants. */
    struct reloq_core_voiced_frame pf = *frame;
    long p_high = pf.noise.tract.highest_formant;
    long p_cap = (long)wb->ref_formants;
    if (p_high < 1)
        p_high = 1;
    if (p_high > p_cap)
        p_high = p_cap;
    pf.noise.tract.highest_formant = p_high;
    if (pf.noise.max_fricative_formants > 5)
        pf.noise.max_fricative_formants = 5;
    pf.noise.bypass_attenuation_db = 0.0f;
    pf.noise.limit_frication_extension = 0;

    /* 2. Companion frame: exact 2x sample count, 8 formants, F6-F8 2x BW. */
    struct reloq_core_voiced_frame cf = *frame;
    float comp_spm = wb->comp.noise.clock.samples_per_millisecond;
    float comp_dur = ((float)n_comp + 0.5f) /
                     (wb->config.duration_scale * comp_spm);
    if (reloq_core_frame_sample_count(comp_dur, wb->config.duration_scale,
                                      comp_spm) != (long)n_comp) {
        comp_dur = ((float)n_comp + 0.25f) /
                   (wb->config.duration_scale * comp_spm);
        if (reloq_core_frame_sample_count(comp_dur, wb->config.duration_scale,
                                          comp_spm) != (long)n_comp)
            return -1;
    }
    cf.noise.duration_ms = comp_dur;
    cf.noise.tract.highest_formant = RELOQ_CORE_ORAL_FORMANTS;
    cf.noise.tract.top_pole_bypass = 0.0f;
    cf.noise.max_fricative_formants = 0;
    cf.noise.bypass_attenuation_db = 0.0f;
    cf.noise.limit_frication_extension = 0;

    static const float kDefaultUpperF[3] = { 5000.0f, 6300.0f, 7500.0f };
    static const float kDefaultUpperB[3] = { 800.0f, 1000.0f, 1200.0f };
    for (int k = 5; k < RELOQ_CORE_ORAL_FORMANTS; ++k) {
        float f = cf.noise.tract.oral[k].frequency_hz;
        float b = cf.noise.tract.oral[k].bandwidth_hz;
        if (f <= 0.0f || b <= 0.0f) {
            f = kDefaultUpperF[k - 5];
            b = kDefaultUpperB[k - 5];
        } else {
            if (f > 10000.0f)
                f = 10000.0f;
            b *= 2.0f;
        }
        cf.noise.tract.oral[k].frequency_hz = f;
        cf.noise.tract.oral[k].bandwidth_hz = b;
    }

    size_t p_done = 0;
    if (reloq_core_voiced_frame_render_owned(
            &wb->partner, &pf, wb->p_out, wb->p_raw_af, wb->p_scratch,
            wb->p_mask, NULL, wb->p_cap, &p_done) ||
        p_done != n_partner)
        return -1;

    size_t c_done = 0;
    if (reloq_core_voiced_frame_render_body(
            &wb->comp, &cf, wb->c_out, wb->c_raw_af, wb->c_scratch,
            wb->c_mask, wb->c_body, wb->c_cap, &c_done, 0) ||
        c_done != n_comp)
        return -1;

    /* Separate cascade (AV+AH) and frication (AF) branches. Low-pass AF at
     * edge_hz (default 8 kHz), boost cascade by voiced_gain (default +6 dB). */
    float *cdst = wb->c22_line + RELOQ_WB_SPAN_22K;
    const float vgain = wb->voiced_gain;
    if (wb->noise_lp.active) {
        for (size_t i = 0; i < n_comp; ++i) {
            float cascade = wb->c_body[i];
            float fric = wb->c_out[i] - cascade;
            float fric_lp = butter4_sample(&wb->noise_lp, fric);
            cdst[i] = cascade * vgain + fric_lp;
        }
    } else {
        for (size_t i = 0; i < n_comp; ++i) {
            float cascade = wb->c_body[i];
            float fric = wb->c_out[i] - cascade;
            cdst[i] = cascade * vgain + fric;
        }
    }

    mix_crossover_block(wb, n_partner);
    return run_resampler(&wb->rs, wb->mix22, n_comp, out, out_cap, written);
}

int reloq_wideband_flush(struct reloq_wideband *wb, float *out,
                         size_t out_cap, size_t *written)
{
    if (!wb || !out || !written)
        return -1;
    *written = 0;

    size_t n_partner = RELOQ_WB_HALF_22K / 2u;
    size_t n_comp = 2u * n_partner;
    if (ensure_scratch(wb, n_partner, n_comp))
        return -1;

    memset(wb->p_out, 0, n_partner * sizeof(float));
    memset(wb->c22_line + RELOQ_WB_SPAN_22K, 0, n_comp * sizeof(float));
    mix_crossover_block(wb, n_partner);

    if (!wb->rs.active) {
        if (n_comp > out_cap)
            return -1;
        memcpy(out, wb->mix22, n_comp * sizeof(float));
        *written = n_comp;
        return 0;
    }

    /* Flush both the crossover tail and the resampler's own half-delay. */
    size_t extra = (size_t)RELOQ_WB_RS_HALF;
    size_t total = n_comp + extra;
    float *padded = calloc(total, sizeof(float));
    if (!padded)
        return -1;
    memcpy(padded, wb->mix22, n_comp * sizeof(float));
    int rc = run_resampler(&wb->rs, padded, total, out, out_cap, written);
    free(padded);
    return rc;
}
