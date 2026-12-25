// USB webcam (UVC, MJPEG) for the Seeed XIAO ESP32S3 Sense on the gripper.
#include <assert.h>
#include <stdlib.h>

#include "esp_camera.h"
#include "esp_check.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "soc/usb_serial_jtag_reg.h"
#include "usb_device_uvc.h"

static const char *TAG = "gripper_camera";

#define MAX_JPEG_BYTES (75 * 1024)
#define IDLE_OFF_US (3 * 1000 * 1000)
#define FLASH_WINDOW_MS 2000

static const struct {
    int width;
    int height;
    framesize_t size;
    int jpeg_quality; // lower is better and larger
} MODES[] = {
    {640, 480, FRAMESIZE_VGA, 12},
    {1280, 720, FRAMESIZE_HD, 16},
    {800, 600, FRAMESIZE_SVGA, 14},
    {320, 240, FRAMESIZE_QVGA, 10},
};

// The USB task must never wait for the camera: the host would lose the board. It
// only sets s_wanted; the video task switches the camera to it.
static volatile int s_wanted;

// Held from taking a frame until it is returned, so that the idle check cannot
// shut the camera down while the video task is reading a frame.
static SemaphoreHandle_t s_lock;
static int s_running = -1; // index in MODES, -1 when the camera is off
static int64_t s_last_use_us;
static camera_fb_t *s_frame;
static uvc_fb_t s_uvc_frame;

static esp_err_t camera_on(int mode)
{
    // Pins of the Sense expansion board
    const camera_config_t config = {
        .pin_pwdn = -1,
        .pin_reset = -1,
        .pin_xclk = 10,
        .pin_sccb_sda = 40,
        .pin_sccb_scl = 39,
        .pin_d7 = 48,
        .pin_d6 = 11,
        .pin_d5 = 12,
        .pin_d4 = 14,
        .pin_d3 = 16,
        .pin_d2 = 18,
        .pin_d1 = 17,
        .pin_d0 = 15,
        .pin_vsync = 38,
        .pin_href = 47,
        .pin_pclk = 13,
        .xclk_freq_hz = 20000000,
        .ledc_timer = LEDC_TIMER_0,
        .ledc_channel = LEDC_CHANNEL_0,
        .pixel_format = PIXFORMAT_JPEG,
        .frame_size = MODES[mode].size,
        .jpeg_quality = MODES[mode].jpeg_quality,
        .fb_count = 2,
        .fb_location = CAMERA_FB_IN_PSRAM,
        .grab_mode = CAMERA_GRAB_LATEST,
    };
    ESP_RETURN_ON_ERROR(esp_camera_init(&config), TAG, "camera init");
    s_running = mode;

    sensor_t *sensor = esp_camera_sensor_get();
    if (sensor->id.PID == OV3660_PID) { // mounted upside down and oversaturated by default
        sensor->set_vflip(sensor, 1);
        sensor->set_brightness(sensor, 1);
        sensor->set_saturation(sensor, -2);
    }
    return ESP_OK;
}

static void camera_off(void)
{
    if (s_running >= 0) {
        esp_camera_deinit();
        s_running = -1;
    }
}

static esp_err_t on_start(uvc_format_t format, int width, int height, int rate, void *ctx)
{
    for (size_t i = 0; i < sizeof(MODES) / sizeof(MODES[0]); i++) {
        if (MODES[i].width == width && MODES[i].height == height) {
            s_wanted = i;
            return ESP_OK;
        }
    }
    return ESP_ERR_NOT_SUPPORTED;
}

static void on_stop(void *ctx)
{
    // The idle check turns the camera off.
}

static uvc_fb_t *on_frame_get(void *ctx)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_last_use_us = esp_timer_get_time();
    int mode = s_wanted;
    if (s_running != mode) {
        camera_off();
        camera_on(mode);
    }
    s_frame = s_running >= 0 ? esp_camera_fb_get() : NULL;
    if (s_frame && s_frame->len > MAX_JPEG_BYTES) {
        esp_camera_fb_return(s_frame);
        s_frame = NULL;
    }
    if (!s_frame) {
        xSemaphoreGive(s_lock);
        return NULL;
    }
    s_uvc_frame = (uvc_fb_t) {
        .buf = s_frame->buf,
        .len = s_frame->len,
        .width = s_frame->width,
        .height = s_frame->height,
        .format = UVC_FORMAT_JPEG,
        .timestamp = s_frame->timestamp,
    };
    return &s_uvc_frame;
}

static void on_frame_return(uvc_fb_t *frame, void *ctx)
{
    esp_camera_fb_return(s_frame);
    s_frame = NULL;
    xSemaphoreGive(s_lock);
}

// Without a working camera, keep the USB port as a serial port that says so:
// the board can then be read and flashed without the BOOT button.
static void check_camera(void)
{
    esp_err_t err = camera_on(0);
    camera_fb_t *frame = err == ESP_OK ? esp_camera_fb_get() : NULL;
    if (!frame) {
        while (true) {
            ESP_LOGE(TAG, "no picture from the camera (%s): check that its board and ribbon cable are seated",
                     esp_err_to_name(err));
            vTaskDelay(pdMS_TO_TICKS(2000));
        }
    }
    ESP_LOGI(TAG, "sensor 0x%04x, %u byte test picture, last reset reason %d",
             esp_camera_sensor_get()->id.PID, (unsigned)frame->len, esp_reset_reason());
    esp_camera_fb_return(frame);
    camera_off();
}

// Drop off the bus long enough for the host to forget the serial port. flash.sh
// uses the time before that to update the board without the BOOT button.
static void leave_serial_port(void)
{
    vTaskDelay(pdMS_TO_TICKS(FLASH_WINDOW_MS));
    esp_log_level_set("*", ESP_LOG_NONE); // the console is this port
    SET_PERI_REG_MASK(USB_SERIAL_JTAG_CONF0_REG, USB_SERIAL_JTAG_PAD_PULL_OVERRIDE);
    CLEAR_PERI_REG_MASK(USB_SERIAL_JTAG_CONF0_REG, USB_SERIAL_JTAG_DP_PULLUP);
    CLEAR_PERI_REG_MASK(USB_SERIAL_JTAG_CONF0_REG, USB_SERIAL_JTAG_USB_PAD_ENABLE);
    vTaskDelay(pdMS_TO_TICKS(500));
}

void app_main(void)
{
    s_lock = xSemaphoreCreateMutex();
    uint8_t *usb_buffer = malloc(MAX_JPEG_BYTES);
    assert(s_lock && usb_buffer);

    check_camera();

    uvc_device_config_t config = {
        .uvc_buffer = usb_buffer,
        .uvc_buffer_size = MAX_JPEG_BYTES,
        .start_cb = on_start,
        .fb_get_cb = on_frame_get,
        .fb_return_cb = on_frame_return,
        .stop_cb = on_stop,
    };
    ESP_ERROR_CHECK(uvc_device_config(0, &config));
    leave_serial_port();
    ESP_ERROR_CHECK(uvc_device_init());

    // The host does not say when it closes the camera, and the board gets hot
    // while the sensor runs.
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(500));
        xSemaphoreTake(s_lock, portMAX_DELAY);
        if (esp_timer_get_time() - s_last_use_us > IDLE_OFF_US) {
            camera_off();
        }
        xSemaphoreGive(s_lock);
    }
}
