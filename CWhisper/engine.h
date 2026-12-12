#include <whisper-server-version.h>
#include <ggml-backend.h>
#include <whisper.h>
#include <parakeet.h>

// Both engines number only GPU devices, including integrated adapters.
static inline const char * whisper_server_gpu(int * ordinal) {
    int index = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        int current = index++;
        if (!ggml_backend_dev_buffer_type(dev)) {
            continue;
        }
        ggml_backend_t probe = ggml_backend_dev_init(dev, NULL);
        if (probe) {
            ggml_backend_free(probe);
            *ordinal = current;
            return ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        }
    }
    return NULL;
}
