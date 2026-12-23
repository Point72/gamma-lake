/* Reads the `basic` fixture lake through the C ABI. */
#define _XOPEN_SOURCE 700
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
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
    released++;
}

/* A one-element timestamp[us, UTC] literal. */
typedef struct Literal {
    int64_t value;
    const void *buffers[2];
    struct ArrowArray array;
    struct ArrowSchema schema;
} Literal;

static void literal_init(Literal *lit, int64_t micros) {
    memset(lit, 0, sizeof(*lit));
    lit->value = micros;
    lit->buffers[0] = NULL;
    lit->buffers[1] = &lit->value;
    lit->array.length = 1;
    lit->array.n_buffers = 2;
    lit->array.buffers = lit->buffers;
    lit->array.release = release_array;
    lit->schema.format = "tsu:UTC";
    lit->schema.name = "";
    lit->schema.flags = ARROW_FLAG_NULLABLE;
    lit->schema.release = release_schema;
}

static int64_t count_rows(struct ArrowArrayStream *stream, int64_t *n_columns) {
    struct ArrowSchema schema;
    CHECK(stream->get_schema(stream, &schema) == 0);
    *n_columns = schema.n_children;
    schema.release(&schema);
    int64_t rows = 0;
    for (;;) {
        struct ArrowArray batch;
        CHECK(stream->get_next(stream, &batch) == 0);
        if (batch.release == NULL) {
            break;
        }
        rows += batch.length;
        batch.release(&batch);
    }
    stream->release(stream);
    return rows;
}

/* 2024-01-03 and 2024-01-07 at midnight UTC, in microseconds. */
#define JAN_3 1704240000000000LL
#define JAN_7 1704585600000000LL

int main(void) {
    CHECK(gamma_lake_abi_header_compatible());

    GammaLake *lake = NULL;
    CHECK(gamma_lake_open(GAMMA_LAKE_FIXTURES "/absent", NULL, &lake) ==
          GAMMA_LAKE_ERR_NOT_INITIALIZED);
    CHECK(strlen(gamma_lake_last_error()) > 0);
    CHECK(gamma_lake_open(GAMMA_LAKE_FIXTURES "/basic", NULL, &lake) == GAMMA_LAKE_OK);
    CHECK(lake != NULL);
    CHECK(strlen(gamma_lake_last_error()) == 0);

    struct ArrowSchema keys;
    CHECK(gamma_lake_sort_keys(lake, &keys) == GAMMA_LAKE_OK);
    CHECK(keys.n_children == 2);
    CHECK(strcmp(keys.children[0]->name, "timestamp") == 0);
    CHECK(strcmp(keys.children[1]->name, "symbol") == 0);
    keys.release(&keys);

    /* timestamp >= Jan 3 AND timestamp <= Jan 7 */
    Literal from, to;
    literal_init(&from, JAN_3);
    literal_init(&to, JAN_7);
    GammaLakeTerm terms[2] = {
        {"timestamp", GAMMA_LAKE_OP_GT_EQ, &from.array, &from.schema},
        {"timestamp", GAMMA_LAKE_OP_LT_EQ, &to.array, &to.schema},
    };
    GammaLakeConjunction conjunction = {terms, 2};
    GammaLakePredicate window = {&conjunction, 1};

    const char *features[] = {"f1", "f3"};
    struct ArrowArrayStream stream;
    released = 0;
    CHECK(gamma_lake_read(lake, features, 2, NULL, 0, &window, &stream) == GAMMA_LAKE_OK);
    CHECK(released == 4);
    CHECK(from.array.release == NULL && from.schema.release == NULL);
    CHECK(to.array.release == NULL && to.schema.release == NULL);

    /* Scans release literals before returning, not when their stream is drained. */
    Literal since;
    literal_init(&since, JAN_3);
    GammaLakeTerm since_term = {"timestamp", GAMMA_LAKE_OP_GT_EQ, &since.array, &since.schema};
    GammaLakeConjunction since_conjunction = {&since_term, 1};
    GammaLakePredicate recent = {&since_conjunction, 1};
    struct ArrowArrayStream index;
    released = 0;
    CHECK(gamma_lake_index(lake, &recent, &index) == GAMMA_LAKE_OK);
    CHECK(released == 2);
    since.value = 0;
    struct ArrowArrayStream latest;
    CHECK(gamma_lake_latest_features(lake, &latest) == GAMMA_LAKE_OK);
    struct ArrowArrayStream transactions;
    CHECK(gamma_lake_transaction_log(lake, NULL, &transactions) == GAMMA_LAKE_OK);

    /* Batches outlive the stream that produced them. */
    struct ArrowArrayStream metadata;
    CHECK(gamma_lake_feature_metadata(lake, NULL, &metadata) == GAMMA_LAKE_OK);
    struct ArrowArray kept;
    CHECK(metadata.get_next(&metadata, &kept) == 0 && kept.release != NULL);
    metadata.release(&metadata);
    CHECK(kept.length > 0 && kept.n_children == 6);
    kept.release(&kept);

    /* Errors leave the output untouched and still consume literals. */
    const char *missing[] = {"nope"};
    struct ArrowArrayStream untouched;
    memset(&untouched, 0, sizeof(untouched));
    CHECK(gamma_lake_read(lake, missing, 1, NULL, 0, NULL, &untouched) ==
          GAMMA_LAKE_ERR_MISSING_FEATURES);
    CHECK(strstr(gamma_lake_last_error(), "nope") != NULL);
    CHECK(untouched.release == NULL);

    literal_init(&from, JAN_3);
    GammaLakeTerm on_feature = {"f1", GAMMA_LAKE_OP_GT, &from.array, &from.schema};
    GammaLakeConjunction bad_conjunction = {&on_feature, 1};
    GammaLakePredicate bad = {&bad_conjunction, 1};
    released = 0;
    CHECK(gamma_lake_read(lake, features, 2, NULL, 0, &bad, &untouched) ==
          GAMMA_LAKE_ERR_INVALID_PREDICATE);
    CHECK(released == 2 && from.array.release == NULL && from.schema.release == NULL);
    CHECK(untouched.release == NULL);
    CHECK(gamma_lake_read(lake, NULL, 1, NULL, 0, NULL, &untouched) ==
          GAMMA_LAKE_ERR_INVALID_ARGUMENT);

    /* A child forked after the library was used cannot use it. */
    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        alarm(60);
        struct ArrowArrayStream forked;
        int ok = gamma_lake_index(lake, NULL, &forked) == GAMMA_LAKE_ERR_FORKED &&
                 strstr(gamma_lake_last_error(), "forked") != NULL;
        _exit(ok ? 0 : 1);
    }
    int child_status;
    CHECK(waitpid(child, &child_status, 0) == child);
    CHECK(WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);

    /* Streams stay valid after the lake is closed. */
    gamma_lake_close(lake);
    gamma_lake_close(NULL);

    int64_t n_columns = 0;
    CHECK(count_rows(&stream, &n_columns) == 12);
    CHECK(n_columns == 4);
    CHECK(count_rows(&index, &n_columns) == 16);
    CHECK(n_columns == 2);
    CHECK(count_rows(&latest, &n_columns) == 5);
    CHECK(n_columns == 6);
    CHECK(count_rows(&transactions, &n_columns) == 0);
    CHECK(n_columns == 7);

    printf("read ok\n");
    return 0;
}
