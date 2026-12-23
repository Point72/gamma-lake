/* Creates a lake in a temporary directory and writes to it through the C ABI. */
#define _XOPEN_SOURCE 700
/* mkdtemp on macOS. */
#define _DARWIN_C_SOURCE
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <gamma_lake.h>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "%s:%d: check failed: %s (last error: %s)\n", __FILE__, __LINE__, \
                    #cond, gamma_lake_last_error());                                       \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

static int released;

static void release_schema(struct ArrowSchema *schema) {
    schema->release = NULL;
    released++;
}

static void release_array(struct ArrowArray *array) {
    array->release = NULL;
}

#define N_ROWS 3

/* Name of the sort key of the lakes and inputs below. */
static const char *key_name = "timestamp";

/*
 * A stream of one batch with a timestamp[us, UTC] column and one value column whose
 * format and name are chosen by the caller. Every value buffer holds N_ROWS 8-byte slots.
 */
typedef struct Input {
    int64_t keys[N_ROWS];
    double values[N_ROWS];
    const void *key_buffers[2];
    const void *value_buffers[2];
    const void *struct_buffers[1];
    struct ArrowSchema key_schema, value_schema;
    struct ArrowSchema *schema_children[2];
    struct ArrowArray key_array, value_array;
    struct ArrowArray *array_children[2];
    int sent;
    int fail;
    struct ArrowArrayStream stream;
} Input;

static int input_get_schema(struct ArrowArrayStream *stream, struct ArrowSchema *out) {
    Input *in = stream->private_data;
    memset(out, 0, sizeof(*out));
    out->format = "+s";
    out->name = "";
    out->n_children = 2;
    out->children = in->schema_children;
    out->release = release_schema;
    return 0;
}

static int input_get_next(struct ArrowArrayStream *stream, struct ArrowArray *out) {
    Input *in = stream->private_data;
    memset(out, 0, sizeof(*out));
    if (in->fail) {
        return EIO;
    }
    if (in->sent++) {
        return 0;
    }
    out->length = N_ROWS;
    out->n_buffers = 1;
    out->buffers = in->struct_buffers;
    out->n_children = 2;
    out->children = in->array_children;
    out->release = release_array;
    return 0;
}

static const char *input_get_last_error(struct ArrowArrayStream *stream) {
    Input *in = stream->private_data;
    return in->fail ? "input failed" : NULL;
}

static void input_release(struct ArrowArrayStream *stream) {
    stream->release = NULL;
    released++;
}

static void column_init(struct ArrowSchema *schema, struct ArrowArray *array,
                        const void **buffers, const char *format, const char *name,
                        const void *data) {
    memset(schema, 0, sizeof(*schema));
    schema->format = format;
    schema->name = name;
    schema->flags = ARROW_FLAG_NULLABLE;
    schema->release = release_schema;
    buffers[0] = NULL;
    buffers[1] = data;
    memset(array, 0, sizeof(*array));
    array->length = N_ROWS;
    array->n_buffers = 2;
    array->buffers = buffers;
    array->release = release_array;
}

static struct ArrowArrayStream *input_init(Input *in, int64_t first_key, const char *format,
                                           const char *name) {
    memset(in, 0, sizeof(*in));
    for (int i = 0; i < N_ROWS; i++) {
        in->keys[i] = first_key + i;
        in->values[i] = (double)(first_key + i);
    }
    column_init(&in->key_schema, &in->key_array, in->key_buffers, "tsu:UTC", key_name,
                in->keys);
    column_init(&in->value_schema, &in->value_array, in->value_buffers, format, name,
                in->values);
    in->schema_children[0] = &in->key_schema;
    in->schema_children[1] = &in->value_schema;
    in->array_children[0] = &in->key_array;
    in->array_children[1] = &in->value_array;
    in->stream.get_schema = input_get_schema;
    in->stream.get_next = input_get_next;
    in->stream.get_last_error = input_get_last_error;
    in->stream.release = input_release;
    in->stream.private_data = in;
    return &in->stream;
}

static int64_t longest_batch;

/* Rows of a stream and the null count of its first column, consuming the stream. */
static int64_t drain(struct ArrowArrayStream *stream, int64_t *first_column_nulls) {
    int64_t rows = 0;
    *first_column_nulls = 0;
    longest_batch = 0;
    for (;;) {
        struct ArrowArray batch;
        CHECK(stream->get_next(stream, &batch) == 0);
        if (batch.release == NULL) {
            break;
        }
        rows += batch.length;
        longest_batch = batch.length > longest_batch ? batch.length : longest_batch;
        *first_column_nulls += batch.children[0]->null_count;
        batch.release(&batch);
    }
    stream->release(stream);
    return rows;
}

/* A struct schema with the single sort key timestamp[us, UTC]. */
static void index_schema_init(struct ArrowSchema *schema, struct ArrowSchema *key,
                              struct ArrowSchema **children) {
    memset(key, 0, sizeof(*key));
    key->format = "tsu:UTC";
    key->name = key_name;
    key->flags = ARROW_FLAG_NULLABLE;
    key->release = release_schema;
    memset(schema, 0, sizeof(*schema));
    schema->format = "+s";
    schema->name = "";
    schema->n_children = 1;
    schema->children = children;
    schema->release = release_schema;
}

/* Creates a new directory under TMPDIR, or /tmp, and writes its path to out. */
static void make_temp_dir(char *out, size_t size, const char *name) {
    const char *tmp = getenv("TMPDIR");
    if (tmp == NULL || *tmp == '\0') {
        tmp = "/tmp";
    }
    CHECK(snprintf(out, size, "%s/%s_XXXXXX", tmp, name) < (int)size);
    CHECK(mkdtemp(out) != NULL);
}

static void remove_tree(const char *path) {
    char command[1100];
    CHECK(snprintf(command, sizeof(command), "rm -rf '%s'", path) < (int)sizeof(command));
    CHECK(system(command) == 0);
}

/* Whether base contains a directory entry starting with prefix. */
static int has_entry(const char *base, const char *prefix) {
    DIR *dir = opendir(base);
    CHECK(dir != NULL);
    int found = 0;
    for (struct dirent *entry; (entry = readdir(dir)) != NULL;) {
        found |= strncmp(entry->d_name, prefix, strlen(prefix)) == 0;
    }
    closedir(dir);
    return found;
}

#if UINTPTR_MAX == 0xFFFFFFFFFFFFFFFFu
/* The same layout is asserted in src/ffi.rs. */
_Static_assert(sizeof(GammaLakeAddOptions) == 56, "GammaLakeAddOptions layout");
_Static_assert(offsetof(GammaLakeAddOptions, reject_new_index_values) == 32,
               "GammaLakeAddOptions layout");
_Static_assert(offsetof(GammaLakeAddOptions, annotations) == 40, "GammaLakeAddOptions layout");
_Static_assert(sizeof(GammaLakeOptions) == 136, "GammaLakeOptions layout");
_Static_assert(offsetof(GammaLakeOptions, lock) == 120, "GammaLakeOptions layout");
_Static_assert(offsetof(GammaLakeOptions, has_memory_limit) == 128, "GammaLakeOptions layout");
_Static_assert(sizeof(GammaLakeErrorInfo) == 96, "GammaLakeErrorInfo layout");
_Static_assert(offsetof(GammaLakeErrorInfo, io_kind) == 32, "GammaLakeErrorInfo layout");
_Static_assert(offsetof(GammaLakeErrorInfo, lock_error) == 88, "GammaLakeErrorInfo layout");
_Static_assert(sizeof(GammaLakeLock) == 56, "GammaLakeLock layout");
_Static_assert(offsetof(GammaLakeOptions, transaction_log_path) == 40, "GammaLakeOptions layout");
_Static_assert(offsetof(GammaLakeOptions, compression) == 56, "GammaLakeOptions layout");
_Static_assert(offsetof(GammaLakeOptions, target_file_size) == 64, "GammaLakeOptions layout");
_Static_assert(offsetof(GammaLakeOptions, batch_size) == 72, "GammaLakeOptions layout");
_Static_assert(offsetof(GammaLakeOptions, validate) == 80, "GammaLakeOptions layout");
_Static_assert(offsetof(GammaLakeOptions, storage_option_keys) == 88, "GammaLakeOptions layout");
_Static_assert(offsetof(GammaLakeOptions, n_storage_options) == 104, "GammaLakeOptions layout");
_Static_assert(offsetof(GammaLakeOptions, memory_limit) == 112, "GammaLakeOptions layout");
#endif

/* Microseconds since the Unix epoch, after sleeping 20 ms so that commits before and after
 * the call are dated apart. */
static int64_t now_micros(void) {
    struct timespec pause = {0, 20 * 1000 * 1000}, now;
    nanosleep(&pause, NULL);
    CHECK(clock_gettime(CLOCK_REALTIME, &now) == 0);
    nanosleep(&pause, NULL);
    return (int64_t)now.tv_sec * 1000000 + now.tv_nsec / 1000;
}

/* Every field of GammaLakeOptions, on a lake whose sort key is not called "timestamp". */
static void test_options(void) {
    char base[1024];
    make_temp_dir(base, sizeof(base), "gamma_lake_options");
    key_name = "date";
    GammaLakeOptions options;
    memset(&options, 0, sizeof(options));
    options.struct_size = sizeof(options);
    options.primary_sort_key = "date";
    options.index_path = "i";
    options.feature_metadata_path = "fm";
    options.table_metadata_path = "tm";
    options.transaction_log_path = "tl";
    options.table_name_prefix = "t_";
    options.compression = "snappy";
    options.target_file_size = 1 << 20;
    options.batch_size = 2;

    struct ArrowSchema key_schema, *key_children[1] = {&key_schema};
    struct ArrowSchema index_schema;
    GammaLake *sentinel = (GammaLake *)&options, *lake = sentinel;
    GammaLakeOptions bad = options;
    bad.struct_size = sizeof(size_t);
    index_schema_init(&index_schema, &key_schema, key_children);
    CHECK(gamma_lake_create_with_options(base, &bad, &index_schema, &lake) ==
          GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(lake == sentinel && index_schema.release == NULL);
    bad = options;
    bad.compression = "nope";
    index_schema_init(&index_schema, &key_schema, key_children);
    CHECK(gamma_lake_create_with_options(base, &bad, &index_schema, &lake) ==
          GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(lake == sentinel && index_schema.release == NULL);
    CHECK(strstr(gamma_lake_last_error(), "compression") != NULL);

    index_schema_init(&index_schema, &key_schema, key_children);
    CHECK(gamma_lake_create_with_options(base, &options, &index_schema, &lake) == GAMMA_LAKE_OK);
    Input in;
    CHECK(gamma_lake_add(lake, input_init(&in, 1, "g", "f"), NULL) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_add_index_rows(lake, input_init(&in, 3, "g", "ignored")) == GAMMA_LAKE_OK);
    gamma_lake_close(lake);
    CHECK(has_entry(base, "i") && has_entry(base, "fm") && has_entry(base, "tm"));
    CHECK(has_entry(base, "tl") && has_entry(base, "t_"));
    CHECK(!has_entry(base, "index") && !has_entry(base, "transaction_log"));

    lake = sentinel;
    CHECK(gamma_lake_open_with_options(base, NULL, &lake) == GAMMA_LAKE_ERR_NOT_INITIALIZED);
    CHECK(lake == sentinel);
    /* Storage options: NULL arrays with a positive count are rejected, valid ones accepted. */
    bad = options;
    bad.n_storage_options = 1;
    CHECK(gamma_lake_open_with_options(base, &bad, &lake) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(lake == sentinel);
    const char *keys[] = {"AWS_REGION"}, *values[] = {"us-east-1"};
    bad.storage_option_keys = keys;
    bad.storage_option_values = values;
    CHECK(gamma_lake_open_with_options(base, &bad, &lake) == GAMMA_LAKE_OK);
    gamma_lake_close(lake);
    CHECK(gamma_lake_open_with_options(base, &options, &lake) == GAMMA_LAKE_OK);
    const char *features[] = {"f"};
    struct ArrowArrayStream out;
    int64_t nulls = 0;
    CHECK(gamma_lake_read(lake, features, 1, NULL, 0, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 5 && nulls == 2 && longest_batch == 2);
    gamma_lake_close(lake);
    options.memory_limit = 1 << 20;
    CHECK(gamma_lake_open_with_options(base, &options, &lake) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_read(lake, features, 1, NULL, 0, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 5 && nulls == 2 && longest_batch == 2);
    gamma_lake_close(lake);
    /* memory_limit 0 is no limit, unless has_memory_limit makes it a limit of 0 bytes. */
    options.memory_limit = 0;
    options.has_memory_limit = 1;
    CHECK(gamma_lake_open_with_options(base, &options, &lake) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_read(lake, features, 1, NULL, 0, NULL, &out) == GAMMA_LAKE_ERR_ENGINE);
    CHECK(strstr(gamma_lake_last_error(), "memory") != NULL);
    gamma_lake_close(lake);
    options.has_memory_limit = 0;
    CHECK(gamma_lake_open_with_options(base, &options, &lake) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_read(lake, features, 1, NULL, 0, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 5);

    /* Annotations: NULL keeps, a non-NULL empty tag list clears. */
    const char *tags[] = {"raw", "daily"};
    CHECK(gamma_lake_annotate(lake, "f", NULL, "a comment", tags, 2) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_annotate(lake, "f", NULL, NULL, tags, 0) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_annotate(lake, "nope", NULL, "x", NULL, 0) ==
          GAMMA_LAKE_ERR_MISSING_FEATURES);
    CHECK(gamma_lake_annotate(lake, "f", "not_a_table", "x", NULL, 0) != GAMMA_LAKE_OK);
    CHECK(gamma_lake_annotate(lake, "f", NULL, "x", NULL, 1) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(gamma_lake_describe(lake, NULL, 0, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 1 && nulls == 0);
    CHECK(gamma_lake_describe(lake, features, 1, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 1);
    const char *addrs[] = {"not_a_table"};
    CHECK(gamma_lake_annotations(lake, features, addrs, 1, &out) != GAMMA_LAKE_OK);
    gamma_lake_close(lake);

    remove_tree(base);
    key_name = "timestamp";
}

/* With validate, a misaligned lake fails while its stream is consumed. */
static void test_validate(void) {
    GammaLakeOptions options;
    memset(&options, 0, sizeof(options));
    options.struct_size = sizeof(options);
    options.validate = 1;
    GammaLake *lake = NULL;
    CHECK(gamma_lake_open_with_options(GAMMA_LAKE_FIXTURES "/misaligned", &options, &lake) ==
          GAMMA_LAKE_OK);
    const char *features[] = {"x", "y"};
    struct ArrowArrayStream out;
    CHECK(gamma_lake_read(lake, features, 2, NULL, 0, NULL, &out) == GAMMA_LAKE_OK);
    int status = 0;
    for (;;) {
        struct ArrowArray batch;
        status = out.get_next(&out, &batch);
        if (status != 0 || batch.release == NULL) {
            break;
        }
        batch.release(&batch);
    }
    CHECK(status != 0);
    const char *message = out.get_last_error(&out);
    CHECK(message != NULL && strstr(message, "differ from the index") != NULL);
    out.release(&out);
    gamma_lake_close(lake);
}

/* A lock that counts its calls, and fails to acquire while lock_fails is set. */
static int lock_acquired, lock_released, lock_errors_freed, lock_context_freed, lock_fails;
static int lock_context, lock_error_object;

static void *lock_acquire(void *context, const char *target, void **guard) {
    CHECK(context == &lock_context && target != NULL && *target != '\0');
    if (lock_fails) {
        return &lock_error_object;
    }
    lock_acquired++;
    *guard = &lock_acquired;
    return NULL;
}

static void *lock_release(void *context, void *guard) {
    (void)context;
    CHECK(guard == &lock_acquired);
    lock_released++;
    return NULL;
}

static const char *lock_error_message(void *context, void *error) {
    (void)context;
    CHECK(error == &lock_error_object);
    return "the lock is busy";
}

static void lock_error_free(void *context, void *error) {
    (void)context;
    CHECK(error == &lock_error_object);
    lock_errors_freed++;
}

static void lock_context_free(void *context) {
    CHECK(context == &lock_context);
    lock_context_freed++;
}

/* The string at row of a utf8 column of a batch. */
static void utf8_value(const struct ArrowArray *column, int64_t row, char *out, size_t size) {
    const int32_t *offsets = column->buffers[1];
    const char *data = column->buffers[2];
    int32_t start = offsets[column->offset + row], end = offsets[column->offset + row + 1];
    CHECK((size_t)(end - start) < size);
    memcpy(out, data + start, (size_t)(end - start));
    out[end - start] = '\0';
}

/* The functions that language bindings use beyond reads and writes. */
static void test_bindings(void) {
    char base[1024];
    make_temp_dir(base, sizeof(base), "gamma_lake_bindings");
    GammaLakeLock lock = {sizeof(lock), &lock_context, lock_acquire, lock_release,
                          lock_error_message, lock_error_free, lock_context_free};
    GammaLakeOptions options;
    memset(&options, 0, sizeof(options));
    options.struct_size = sizeof(options);
    options.lock = &lock;
    struct ArrowSchema key_schema, *key_children[1] = {&key_schema};
    struct ArrowSchema index_schema;
    GammaLake *lake = NULL;
    index_schema_init(&index_schema, &key_schema, key_children);
    CHECK(gamma_lake_create_with_options(base, &options, &index_schema, &lake) == GAMMA_LAKE_OK);
    CHECK(lock_acquired > 0 && lock_acquired == lock_released);

    CHECK(strstr(gamma_lake_location(lake), "gamma_lake_bindings") != NULL);
    CHECK(strcmp(gamma_lake_primary_sort_key(lake), "timestamp") == 0);
    CHECK(gamma_lake_location(NULL) == NULL && gamma_lake_primary_sort_key(NULL) == NULL);

    /* Annotations passed to add are written with the feature. */
    const char *tags[] = {"raw"};
    GammaLakeAnnotation note = {"f", NULL, "written with f", tags, 1};
    GammaLakeAddOptions add = {sizeof(add), "me", GAMMA_LAKE_SIGNAL_FEATURE, GAMMA_LAKE_OVERLAP_COPY, NULL, 0, &note, 1};
    Input in;
    CHECK(gamma_lake_add(lake, input_init(&in, 1, "g", "f"), &add) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_add(lake, input_init(&in, 1, "g", "h"), NULL) == GAMMA_LAKE_OK);
    struct ArrowArrayStream out;
    int64_t nulls = 0;
    const char *f[] = {"f"};
    CHECK(gamma_lake_describe(lake, f, 1, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 1);

    /* Schemas. */
    struct ArrowSchema schema;
    CHECK(gamma_lake_feature_metadata_schema(lake, &schema) == GAMMA_LAKE_OK);
    CHECK(schema.n_children > 0);
    schema.release(&schema);
    CHECK(gamma_lake_table_metadata_schema(lake, &schema) == GAMMA_LAKE_OK);
    schema.release(&schema);
    CHECK(gamma_lake_transaction_log_schema(lake, &schema) == GAMMA_LAKE_OK);
    schema.release(&schema);
    CHECK(gamma_lake_feature_metadata_schema(lake, NULL) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);

    /* resolve gives the rows that read_selected reads. */
    CHECK(gamma_lake_resolve(lake, f, 1, NULL, 0, &out) == GAMMA_LAKE_OK);
    struct ArrowArray batch;
    CHECK(out.get_next(&out, &batch) == 0 && batch.length == 1 && batch.n_children == 4);
    char name[64], table_addr[256], signal_type[64];
    utf8_value(batch.children[0], 0, name, sizeof(name));
    utf8_value(batch.children[1], 0, table_addr, sizeof(table_addr));
    utf8_value(batch.children[2], 0, signal_type, sizeof(signal_type));
    CHECK(strcmp(name, "f") == 0 && strcmp(signal_type, "feature") == 0);
    batch.release(&batch);
    out.release(&out);
    int64_t versions[] = {0};
    CHECK(gamma_lake_resolve_versions(lake, f, versions, 1, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 1);
    GammaLakeSelectedFeature selected = {name, table_addr, signal_type, NULL};
    CHECK(gamma_lake_read_selected(lake, &selected, 1, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == N_ROWS && nulls == 0);
    CHECK(gamma_lake_read_selected_schema(lake, &selected, 1, &schema) == GAMMA_LAKE_OK);
    CHECK(schema.n_children == 2);
    schema.release(&schema);
    selected.table_addr = NULL;
    CHECK(gamma_lake_read_selected(lake, &selected, 1, NULL, &out) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);

    /* Expressions and annotations of several features in one call. */
    const char *roots[] = {"f"};
    GammaLakeExpression expression = {"twice_f", "pl.col('f') * 2", roots, 1};
    CHECK(gamma_lake_add_expressions(lake, &expression, 1, "me") == GAMMA_LAKE_OK);
    CHECK(gamma_lake_latest_features(lake, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 3);
    GammaLakeAnnotation notes[] = {{"f", NULL, "f again", NULL, 0}, {"h", NULL, NULL, tags, 0}};
    CHECK(gamma_lake_annotate_many(lake, notes, 2) == GAMMA_LAKE_OK);
    notes[1].feature_name = NULL;
    CHECK(gamma_lake_annotate_many(lake, notes, 2) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);

    /* f and h move into one table, after which they share it. */
    const char *fh[] = {"f", "h"};
    char *table = NULL;
    CHECK(gamma_lake_consolidate(lake, fh, 2, &table) == GAMMA_LAKE_OK && table != NULL);
    gamma_lake_string_free(table);
    CHECK(gamma_lake_consolidate(lake, fh, 2, &table) == GAMMA_LAKE_OK && table == NULL);
    CHECK(gamma_lake_consolidate(lake, fh, 2, NULL) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    gamma_lake_string_free(NULL);

    /* Freshly written tables are in key order. */
    CHECK(gamma_lake_sort_tables(lake, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 0);
    CHECK(gamma_lake_sort_tables(NULL, &out) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);

    /* Feature tables. A provider needs the codec of a DataFusion session. */
    GammaLakeFeatureTable *feature_table = NULL;
    CHECK(gamma_lake_feature_table(lake, fh, 2, NULL, 0, &feature_table) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_feature_table_schema(feature_table, &schema) == GAMMA_LAKE_OK);
    CHECK(schema.n_children == 3);
    schema.release(&schema);
    CHECK(gamma_lake_feature_table_features(feature_table, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 2);
    void *provider = NULL;
    CHECK(gamma_lake_feature_table_provider(feature_table, NULL, &provider) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    gamma_lake_feature_table_free(feature_table);
    gamma_lake_table_provider_free(NULL);
    CHECK(gamma_lake_feature_table(lake, f, 1, NULL, 0, NULL) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);

    /* Error details: an unsupported input, then a lock that fails. */
    GammaLakeErrorInfo info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    CHECK(gamma_lake_add(lake, input_init(&in, 1, "tiM", "months"), NULL) == GAMMA_LAKE_ERR_UNSUPPORTED);
    CHECK(gamma_lake_last_error_info(&info) == GAMMA_LAKE_OK);
    CHECK(info.status == GAMMA_LAKE_ERR_UNSUPPORTED && info.cause_status == GAMMA_LAKE_ERR_UNSUPPORTED);
    CHECK(strstr(info.message, "months") != NULL && strcmp(info.message, info.cause_message) == 0);
    CHECK(info.phase == NULL && info.n_committed == 0 && info.table == NULL && info.lock_error == NULL);
    CHECK(info.io_kind == GAMMA_LAKE_IO_NONE);
    info.struct_size = 1;
    CHECK(gamma_lake_last_error_info(&info) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(gamma_lake_last_error_info(NULL) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(strstr(gamma_lake_last_error(), "months") != NULL);
    info.struct_size = sizeof(info);
    lock_fails = 1;
    int status = gamma_lake_add(lake, input_init(&in, 1, "g", "busy"), NULL);
    CHECK(status == GAMMA_LAKE_ERR_LOCK || status == GAMMA_LAKE_ERR_WRITE);
    CHECK(strstr(gamma_lake_last_error(), "the lock is busy") != NULL);
    CHECK(gamma_lake_last_error_info(&info) == GAMMA_LAKE_OK);
    CHECK(info.cause_status == GAMMA_LAKE_ERR_LOCK && info.lock_error == &lock_error_object);
    lock_fails = 0;
    CHECK(gamma_lake_index(lake, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == N_ROWS);
    CHECK(lock_errors_freed > 0);

    /* The unstable test counters. */
    size_t live = gamma_lake_unstable_live_streams();
    CHECK(gamma_lake_index(lake, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_unstable_live_streams() == live + 1);
    CHECK(drain(&out, &nulls) == N_ROWS && gamma_lake_unstable_live_streams() == live);
    (void)gamma_lake_unstable_sorted_scans();
    (void)gamma_lake_unstable_ordered_scan_fallbacks();

    CHECK(lock_context_freed == 0);
    gamma_lake_close(lake);
    CHECK(lock_context_freed == 1);

    /* The library owns the lock's context even when the call fails. */
    lake = NULL;
    lock_context_freed = 0;
    options.compression = "nope";
    CHECK(gamma_lake_open_with_options(base, &options, &lake) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(lake == NULL && lock_context_freed == 1);
    remove_tree(base);
}

int main(void) {
    CHECK(gamma_lake_abi_header_compatible());

    char base[1024];
    make_temp_dir(base, sizeof(base), "gamma_lake_write");

    struct ArrowSchema key_schema, *key_children[1] = {&key_schema};
    struct ArrowSchema index_schema;
    /* The schema is consumed even when the call fails. */
    index_schema_init(&index_schema, &key_schema, key_children);
    released = 0;
    CHECK(gamma_lake_create(base, NULL, &index_schema, NULL) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(index_schema.release == NULL && released == 1);

    GammaLake *lake = NULL;
    index_schema_init(&index_schema, &key_schema, key_children);
    CHECK(gamma_lake_create(base, NULL, &index_schema, &lake) == GAMMA_LAKE_OK);
    CHECK(lake != NULL && index_schema.release == NULL);

    Input in;
    released = 0;
    CHECK(gamma_lake_add(lake, input_init(&in, 1, "g", "f"), NULL) == GAMMA_LAKE_OK);
    CHECK(in.stream.release == NULL && released == 2);

    /* Bad options and inputs fail before writing and still consume the stream. */
    GammaLakeAddOptions options = {sizeof(options), "me", GAMMA_LAKE_SIGNAL_TARGET,
                                   GAMMA_LAKE_OVERLAP_COPY, "{\"window\": 5}", 0, NULL, 0};
    GammaLakeAddOptions short_options = options;
    short_options.struct_size = 1;
    released = 0;
    CHECK(gamma_lake_add(lake, input_init(&in, 1, "g", "y"), &short_options) ==
          GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(in.stream.release == NULL && released == 2);
    GammaLakeAddOptions bad_signal = options;
    bad_signal.signal_type = 7;
    CHECK(gamma_lake_add(lake, input_init(&in, 1, "g", "y"), &bad_signal) ==
          GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(in.stream.release == NULL);
    CHECK(gamma_lake_add(lake, input_init(&in, 1, "tiM", "months"), NULL) ==
          GAMMA_LAKE_ERR_UNSUPPORTED);
    CHECK(strstr(gamma_lake_last_error(), "months") != NULL);
    CHECK(in.stream.release == NULL);
    CHECK(gamma_lake_add(lake, NULL, NULL) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);

    CHECK(gamma_lake_add(lake, input_init(&in, 1, "g", "y"), &options) == GAMMA_LAKE_OK);

    /* An input stream that fails is released and writes nothing. */
    released = 0;
    input_init(&in, 10, "g", "f");
    in.fail = 1;
    CHECK(gamma_lake_add(lake, &in.stream, NULL) != GAMMA_LAKE_OK);
    CHECK(strstr(gamma_lake_last_error(), "input failed") != NULL);
    CHECK(in.stream.release == NULL && released == 2);

    /* Keys 3, 4 and 5: two new index rows that every table reads as null. */
    CHECK(gamma_lake_add_index_rows(lake, input_init(&in, 3, "g", "ignored")) == GAMMA_LAKE_OK);
    CHECK(in.stream.release == NULL);
    gamma_lake_close(lake);

    lake = NULL;
    CHECK(gamma_lake_open(base, NULL, &lake) == GAMMA_LAKE_OK);
    const char *features[] = {"f"};
    const char *targets[] = {"y"};
    struct ArrowArrayStream out;
    int64_t nulls = 0;
    CHECK(gamma_lake_read(lake, features, 1, NULL, 0, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 5 && nulls == 2);
    CHECK(gamma_lake_read(lake, NULL, 0, targets, 1, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 5 && nulls == 2);
    CHECK(gamma_lake_read(lake, NULL, 0, features, 1, NULL, &out) ==
          GAMMA_LAKE_ERR_MISREGISTERED_TARGETS);

    /* f, y and the index rows each logged pending and success; failed calls never started. */
    CHECK(gamma_lake_transaction_log(lake, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 6 && nulls == 0);

    /* With reject_new_index_values, keys 4 to 6 fail because 6 is new; 3 to 5 are not. */
    GammaLakeAddOptions reject = {sizeof(reject), NULL, GAMMA_LAKE_SIGNAL_FEATURE,
                                  GAMMA_LAKE_OVERLAP_COPY, NULL, 1, NULL, 0};
    CHECK(gamma_lake_add(lake, input_init(&in, 4, "g", "r"), &reject) ==
          GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    CHECK(in.stream.release == NULL);
    CHECK(gamma_lake_add(lake, input_init(&in, 3, "g", "r"), &reject) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_index(lake, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 5);

    /* An as-of feature at keys 1 to 3 carries key 3 forward to keys 4 and 5. */
    GammaLakeAddOptions as_of = {sizeof(as_of), NULL, GAMMA_LAKE_SIGNAL_AS_OF,
                                 GAMMA_LAKE_OVERLAP_COPY, "{\"strategy\": \"backward\"}", 0, NULL, 0};
    int64_t before_as_of = now_micros();
    CHECK(gamma_lake_add(lake, input_init(&in, 1, "g", "a"), &as_of) == GAMMA_LAKE_OK);
    const char *as_of_names[] = {"a"};
    int64_t versions[] = {0};
    CHECK(gamma_lake_read_versions(lake, as_of_names, versions, 1, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 5 && nulls == 0);
    versions[0] = 1;
    CHECK(gamma_lake_read_versions(lake, as_of_names, versions, 1, NULL, &out) ==
          GAMMA_LAKE_ERR_MISSING_FEATURES);
    CHECK(gamma_lake_read_versions(lake, as_of_names, NULL, 1, NULL, &out) ==
          GAMMA_LAKE_ERR_INVALID_ARGUMENT);

    /* Restoring to before the as-of write drops a and keeps f. */
    CHECK(gamma_lake_restore(lake, before_as_of) == GAMMA_LAKE_OK);
    CHECK(gamma_lake_read(lake, as_of_names, 1, NULL, 0, NULL, &out) ==
          GAMMA_LAKE_ERR_MISSING_FEATURES);
    CHECK(gamma_lake_read(lake, features, 1, NULL, 0, NULL, &out) == GAMMA_LAKE_OK);
    CHECK(drain(&out, &nulls) == 5 && nulls == 2);
    CHECK(gamma_lake_restore(NULL, before_as_of) == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    gamma_lake_close(lake);

    remove_tree(base);
    test_options();
    test_validate();
    test_bindings();
    printf("write ok\n");
    return 0;
}
