/* GTK3 movie capture. Part of VICE, distributed under GPL-2.0-or-later. */

#include "vice.h"

#include <math.h>
#include <cairo.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "lib.h"
#include "recording.h"
#include "screenshot.h"
#include "videoarch.h"

/** \brief Per-movie buffers and the output size fixed at capture start. */
struct movie_capture_s {
    video_canvas_t *canvas;
    uint8_t *source;
    uint8_t *output;
    int source_width;
    int source_height;
    int width;
    int height;
};

/* The renderer has already applied the machine's pixel aspect ratio, the
   user's aspect setting and the window size. Exclude the surrounding bars.
   Movie headers have fixed dimensions, so sample the layout only once. */
static movie_capture_t *recording_open(video_canvas_t *canvas)
{
    movie_capture_t *recording;
    double width;
    double height;

    if (canvas == NULL) {
        return NULL;
    }
    pthread_mutex_lock(&canvas->lock);
    width = canvas->screen_display_w;
    height = canvas->screen_display_h;
    pthread_mutex_unlock(&canvas->lock);

    /* No realized window (e.g. -console): retain the native recording path. */
    if (!(width >= 2 && width <= 16384 && height >= 2 && height <= 16384)) {
        return NULL;
    }
    recording = lib_calloc(1, sizeof(*recording));
    recording->canvas = canvas;
    recording->width = (int)lround(width);
    recording->height = (int)lround(height);
    return recording;
}

static void recording_close(movie_capture_t *recording)
{
    lib_free(recording->source);
    lib_free(recording->output);
    lib_free(recording);
}

/* Each worker has its own Cairo objects and can sample neighboring source
   rows across strip boundaries.
   Both GTK backends render RGBA. Cairo RGB24 scales the three color channels
   independently and ignores the fourth byte. */
static int scale_rows(const movie_capture_t *rec, int first, int end,
                      cairo_filter_t filter, int flipx, int flipy)
{
    cairo_surface_t *source;
    cairo_surface_t *output;
    cairo_t *cr;
    cairo_status_t status;

    source = cairo_image_surface_create_for_data(rec->source, CAIRO_FORMAT_RGB24,
                rec->source_width, rec->source_height, 4 * rec->source_width);
    output = cairo_image_surface_create_for_data(rec->output + (size_t)first * rec->width * 4,
                CAIRO_FORMAT_RGB24, rec->width, end - first, 4 * rec->width);
    cr = cairo_create(output);
    cairo_translate(cr, flipx ? rec->width : 0, (flipy ? rec->height : 0) - first);
    cairo_scale(cr, (flipx ? -1.0 : 1.0) * rec->width / rec->source_width,
                    (flipy ? -1.0 : 1.0) * rec->height / rec->source_height);
    cairo_set_source_surface(cr, source, 0, 0);
    cairo_pattern_set_filter(cairo_get_source(cr), filter);
    cairo_pattern_set_extend(cairo_get_source(cr), CAIRO_EXTEND_PAD);
    cairo_set_operator(cr, CAIRO_OPERATOR_SOURCE);
    cairo_paint(cr);
    status = cairo_status(cr);
    cairo_destroy(cr);
    cairo_surface_destroy(output);
    cairo_surface_destroy(source);
    return status == CAIRO_STATUS_SUCCESS ? 0 : -1;
}

/* Render once on the emulation thread. Only the final scaling step can run
   in parallel, with no calls into the emulator or GTK widgets. */
static int recording_frame(movie_capture_t *rec, screenshot_t *shot)
{
    video_canvas_t *canvas = rec->canvas;
    const draw_buffer_t *buffer = canvas->draw_buffer;
    const viewport_t *view = canvas->viewport;
    const video_render_config_t *config = canvas->videoconfig;
    int width = buffer->canvas_physical_width;
    int height = buffer->canvas_physical_height;
    int flipx = config->flipx;
    int flipy = config->flipy;
    int strips = 1;
    int failed = 0;
    int i;
    cairo_filter_t filter;

    if (width <= 0 || height <= 0) {
        return -1;
    }
    if (rec->source_width != width || rec->source_height != height) {
        lib_free(rec->source);
        rec->source = lib_calloc((size_t)width * height, 4);
        rec->source_width = width;
        rec->source_height = height;
    }

    /* Use the same visible area and integer scaling as video_canvas_refresh_all. */
    video_canvas_render(canvas, rec->source,
        MIN(buffer->canvas_width, canvas->geometry->screen_size.width - view->first_x) * config->scalex,
        MIN(buffer->canvas_height, view->last_line - view->first_line + 1) * config->scaley,
        view->first_x + canvas->geometry->extra_offscreen_border_left, view->first_line,
        view->x_offset * config->scalex, view->y_offset * config->scaley, width * 4);

    shot->width = rec->width;
    shot->height = rec->height;
    if (width == rec->width && height == rec->height && !flipx && !flipy) {
        shot->recording_pixels = rec->source;
        return 0;
    }

    filter = config->glfilter == VIDEO_GLFILTER_NEAREST ? CAIRO_FILTER_NEAREST :
             config->glfilter == VIDEO_GLFILTER_BICUBIC ? CAIRO_FILTER_BEST : CAIRO_FILTER_BILINEAR;
    if (rec->output == NULL) {
        rec->output = lib_malloc((size_t)rec->width * rec->height * 4);
    }
    shot->recording_pixels = rec->output;
#ifdef _OPENMP
    /* Bicubic scaling is expensive at window resolution. Bound the number of
       workers and keep small frames and cheap filters single-threaded. */
    if (filter == CAIRO_FILTER_BEST) {
        strips = MIN(omp_get_max_threads(), MIN(8, 1 + rec->width * rec->height / (512 * 384)));
    }
#pragma omp parallel for if(strips > 1) num_threads(strips) reduction(|:failed)
#endif
    for (i = 0; i < strips; i++) {
        failed |= scale_rows(rec, rec->height * i / strips, rec->height * (i + 1) / strips,
                             filter, flipx, flipy);
    }
    return failed;
}

/** \brief Register GTK3's display renderer for movie recordings. */
void gtk3_recording_init(void)
{
    static const movie_renderer_t renderer = {
        recording_open,
        recording_frame,
        recording_close
    };

    screenshot_set_movie_renderer(&renderer);
}
