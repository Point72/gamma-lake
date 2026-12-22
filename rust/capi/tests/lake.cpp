/* Writes and reads a lake through gamma_lake.hpp and checks the values. */
#include <gamma_lake.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <unistd.h>

int second_translation_unit(); /* lake_second_tu.cpp */

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << __FILE__ << ":" << __LINE__ << ": check failed: " #cond "\n";     \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace gl = gamma_lake;
using Column = std::vector<std::optional<double>>;

static int released = 0;

/* Microseconds since the epoch of 2024-01-<day> 00:00 UTC. */
static int64_t day(int d) { return 1704067200000000LL + (d - 1) * 86400000000LL; }

/* ---- Arrow arrays built by the test. Each owns its buffers through private_data. */

struct Buffers {
    std::vector<int64_t> ints;
    std::vector<double> doubles;
    std::string chars;
    std::vector<int32_t> offsets;
    std::vector<const void *> pointers;
    std::vector<ArrowArray *> children;
    std::vector<std::unique_ptr<ArrowArray>> owned_children;
};

static void release_array(ArrowArray *array) noexcept {
    for (int64_t i = 0; i < array->n_children; i++) {
        if (array->children[i]->release != nullptr) {
            array->children[i]->release(array->children[i]);
        }
    }
    delete static_cast<Buffers *>(array->private_data);
    array->release = nullptr;
    released++;
}

static void release_child(ArrowArray *array) noexcept {
    delete static_cast<Buffers *>(array->private_data);
    array->release = nullptr;
}

struct SchemaData {
    std::string format, name;
    std::vector<std::unique_ptr<ArrowSchema>> children;
    std::vector<ArrowSchema *> pointers;
};

static void release_schema(ArrowSchema *schema) noexcept {
    for (int64_t i = 0; i < schema->n_children; i++) {
        if (schema->children[i]->release != nullptr) {
            schema->children[i]->release(schema->children[i]);
        }
    }
    delete static_cast<SchemaData *>(schema->private_data);
    schema->release = nullptr;
    released++;
}

static ArrowSchema leaf_schema(const std::string &format, const std::string &name) {
    auto *data = new SchemaData{format, name, {}, {}};
    ArrowSchema out{};
    out.format = data->format.c_str();
    out.name = data->name.c_str();
    out.flags = ARROW_FLAG_NULLABLE;
    out.release = release_schema;
    out.private_data = data;
    return out;
}

/* An array of int64-backed values (int64 or timestamp) or doubles, without nulls. */
static ArrowArray fixed_array(std::vector<int64_t> ints, std::vector<double> doubles,
                              void (*release)(ArrowArray *) noexcept) {
    auto *data = new Buffers{};
    data->ints = std::move(ints);
    data->doubles = std::move(doubles);
    data->pointers = {nullptr, data->ints.empty() ? static_cast<const void *>(data->doubles.data())
                                                  : static_cast<const void *>(data->ints.data())};
    ArrowArray out{};
    out.length = static_cast<int64_t>(data->ints.empty() ? data->doubles.size() : data->ints.size());
    out.n_buffers = 2;
    out.buffers = data->pointers.data();
    out.release = release;
    out.private_data = data;
    return out;
}

static gl::Term timestamp_term(int32_t op, std::vector<int64_t> values) {
    return gl::Term("timestamp", op, gl::Array(fixed_array(std::move(values), {}, release_array)),
                    gl::Schema(leaf_schema("tsu:UTC", "")));
}

static gl::Term string_term(const std::string &column, int32_t op, const std::string &value) {
    auto *data = new Buffers{};
    data->chars = value;
    data->offsets = {0, static_cast<int32_t>(value.size())};
    data->pointers = {nullptr, data->offsets.data(), data->chars.data()};
    ArrowArray array{};
    array.length = 1;
    array.n_buffers = 3;
    array.buffers = data->pointers.data();
    array.release = release_array;
    array.private_data = data;
    return gl::Term(column, op, gl::Array(std::move(array)), gl::Schema(leaf_schema("u", "")));
}

/* ---- Input streams: one batch with a timestamp key and double columns. */

struct Input {
    std::vector<int64_t> keys;
    std::vector<std::pair<std::string, std::vector<double>>> columns;
    bool sent = false;
};

static ArrowSchema input_schema(const Input &in) {
    auto *data = new SchemaData{"+s", "", {}, {}};
    data->children.push_back(std::make_unique<ArrowSchema>(leaf_schema("tsu:UTC", "timestamp")));
    for (const auto &column : in.columns) {
        data->children.push_back(std::make_unique<ArrowSchema>(leaf_schema("g", column.first)));
    }
    for (auto &child : data->children) {
        data->pointers.push_back(child.get());
    }
    ArrowSchema out{};
    out.format = data->format.c_str();
    out.name = data->name.c_str();
    out.n_children = static_cast<int64_t>(data->pointers.size());
    out.children = data->pointers.data();
    out.release = release_schema;
    out.private_data = data;
    return out;
}

static int input_get_schema(ArrowArrayStream *stream, ArrowSchema *out) noexcept {
    *out = input_schema(*static_cast<Input *>(stream->private_data));
    return 0;
}

static int input_get_next(ArrowArrayStream *stream, ArrowArray *out) noexcept {
    auto *in = static_cast<Input *>(stream->private_data);
    *out = ArrowArray{};
    if (in->sent) {
        return 0;
    }
    in->sent = true;
    auto *data = new Buffers{};
    data->owned_children.push_back(
        std::make_unique<ArrowArray>(fixed_array(in->keys, {}, release_child)));
    for (const auto &column : in->columns) {
        data->owned_children.push_back(
            std::make_unique<ArrowArray>(fixed_array({}, column.second, release_child)));
    }
    for (auto &child : data->owned_children) {
        data->children.push_back(child.get());
    }
    data->pointers = {nullptr};
    out->length = static_cast<int64_t>(in->keys.size());
    out->n_buffers = 1;
    out->buffers = data->pointers.data();
    out->n_children = static_cast<int64_t>(data->children.size());
    out->children = data->children.data();
    out->release = release_array;
    out->private_data = data;
    return 0;
}

static const char *input_get_last_error(ArrowArrayStream *) noexcept { return nullptr; }

static void input_release(ArrowArrayStream *stream) noexcept {
    delete static_cast<Input *>(stream->private_data);
    stream->release = nullptr;
}

static gl::Stream input(std::vector<int> days,
                        std::vector<std::pair<std::string, double>> scales = {}) {
    auto *in = new Input{};
    for (int d : days) {
        in->keys.push_back(day(d));
    }
    for (const auto &[name, scale] : scales) {
        std::vector<double> values;
        for (int d : days) {
            values.push_back(scale * d);
        }
        in->columns.emplace_back(name, std::move(values));
    }
    ArrowArrayStream raw{};
    raw.get_schema = input_get_schema;
    raw.get_next = input_get_next;
    raw.get_last_error = input_get_last_error;
    raw.release = input_release;
    raw.private_data = in;
    return gl::Stream(std::move(raw));
}

static gl::Schema index_schema() {
    Input keys_only;
    return gl::Schema(input_schema(keys_only));
}

/* ---- Reading results. */

struct Result {
    std::map<std::string, Column> columns;
    size_t rows = 0;
    int64_t longest_batch = 0;
};

static bool is_valid(const ArrowArray *array, int64_t i) {
    if (array->null_count == 0 || array->buffers[0] == nullptr) {
        return true;
    }
    auto *bits = static_cast<const uint8_t *>(array->buffers[0]);
    int64_t bit = array->offset + i;
    return (bits[bit / 8] >> (bit % 8)) & 1;
}

/* Collects double and int64-backed columns as doubles; other columns are skipped. */
static Result collect(gl::Stream stream) {
    Result out;
    gl::Schema schema = stream.schema();
    for (;;) {
        gl::Array batch = stream.next();
        if (!batch) {
            break;
        }
        const ArrowArray *raw = batch.get();
        out.rows += static_cast<size_t>(raw->length);
        out.longest_batch = std::max(out.longest_batch, raw->length);
        for (int64_t c = 0; c < raw->n_children; c++) {
            const ArrowSchema *field = schema.get()->children[c];
            const ArrowArray *column = raw->children[c];
            std::string format = field->format;
            bool ints = format == "l" || format.rfind("ts", 0) == 0;
            if (!ints && format != "g") {
                continue;
            }
            Column &values = out.columns[field->name];
            for (int64_t i = 0; i < column->length; i++) {
                int64_t at = column->offset + i;
                if (!is_valid(column, i)) {
                    values.push_back(std::nullopt);
                } else if (ints) {
                    values.push_back(static_cast<double>(static_cast<const int64_t *>(column->buffers[1])[at]));
                } else {
                    values.push_back(static_cast<const double *>(column->buffers[1])[at]);
                }
            }
        }
    }
    return out;
}

using Texts = std::vector<std::optional<std::string>>;

/* Utf8 columns as strings and list columns as their lengths, as text. */
static std::map<std::string, Texts> texts(gl::Stream stream) {
    std::map<std::string, Texts> out;
    gl::Schema schema = stream.schema();
    for (;;) {
        gl::Array batch = stream.next();
        if (!batch) {
            break;
        }
        const ArrowArray *raw = batch.get();
        for (int64_t c = 0; c < raw->n_children; c++) {
            std::string format = schema.get()->children[c]->format;
            const ArrowArray *column = raw->children[c];
            if (format != "u" && format != "vu" && format != "+l") {
                continue;
            }
            Texts &values = out[schema.get()->children[c]->name];
            auto *offsets = static_cast<const int32_t *>(column->buffers[1]);
            for (int64_t i = 0; i < column->length; i++) {
                int64_t at = column->offset + i;
                if (!is_valid(column, i)) {
                    values.push_back(std::nullopt);
                } else if (format == "vu") {
                    /* A 16-byte view: the length, then the bytes inline (up to 12) or a
                     * prefix, a data buffer index and an offset. */
                    auto *view = static_cast<const char *>(column->buffers[1]) + 16 * at;
                    int32_t length;
                    std::memcpy(&length, view, 4);
                    if (length <= 12) {
                        values.push_back(std::string(view + 4, length));
                    } else {
                        int32_t buffer, offset;
                        std::memcpy(&buffer, view + 8, 4);
                        std::memcpy(&offset, view + 12, 4);
                        auto *data = static_cast<const char *>(column->buffers[2 + buffer]);
                        values.push_back(std::string(data + offset, length));
                    }
                } else if (format == "+l") {
                    values.push_back(std::to_string(offsets[at + 1] - offsets[at]));
                } else {
                    auto *data = static_cast<const char *>(column->buffers[2]);
                    values.push_back(std::string(data + offsets[at], data + offsets[at + 1]));
                }
            }
        }
    }
    return out;
}

static Column days(std::vector<int> ds) {
    Column out;
    for (int d : ds) {
        out.push_back(static_cast<double>(day(d)));
    }
    return out;
}

/* ---- Tests. */

static void test_term_ownership() {
    released = 0;
    {
        gl::Predicate predicate;
        predicate.emplace_back();
        for (int i = 0; i < 9; i++) {
            predicate[0].push_back(timestamp_term(GAMMA_LAKE_OP_EQ, {day(1)}));
        }
        gl::Predicate moved = std::move(predicate);
        CHECK(released == 0);
        moved[0][0] = timestamp_term(GAMMA_LAKE_OP_EQ, {day(2)});
        CHECK(released == 2);
    }
    CHECK(released == 20);

    gl::Stream empty;
    CHECK(!empty);
    gl::Stream stream = input({1}, {});
    gl::Stream other = std::move(stream);
    CHECK(!stream && other);
}

static void test_lake(const std::string &base) {
    gl::Options options;
    options.table_name_prefix = "cpp_";
    options.batch_size = 2;
    options.storage_options["AWS_REGION"] = "us-east-1";
    gl::Lake lake = gl::Lake::create(base, index_schema(), options);

    gl::Schema keys = lake.sort_keys();
    CHECK(keys.get()->n_children == 1 && std::strcmp(keys.get()->children[0]->name, "timestamp") == 0);

    gl::AddOptions alice;
    alice.owner = "alice";
    lake.add(input({1, 2, 3, 4}, {{"f", 1.0}}), alice);
    lake.add(input({1, 2}, {{"g", 10.0}}));
    gl::AddOptions target;
    target.signal_type = GAMMA_LAKE_SIGNAL_TARGET;
    lake.add(input({1, 2, 3, 4}, {{"y", 100.0}}), target);
    lake.add_index_rows(input({5, 6}));

    /* Each of the four writes logged pending and then success. */
    Texts statuses = texts(lake.transaction_log())["status"];
    CHECK(statuses.size() == 8 && std::count(statuses.begin(), statuses.end(), "success") == 4);
    gl::AddOptions known_keys;
    known_keys.reject_new_index_values = true;
    try {
        lake.add(input({6, 7}, {{"k", 1.0}}), known_keys);
        CHECK(false);
    } catch (const gl::Error &e) {
        CHECK(e.status() == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    }

    Result all = collect(lake.read({"g", "f"}, {"y"}));
    CHECK(all.rows == 6 && all.longest_batch == 2);
    CHECK(all.columns["timestamp"] == days({1, 2, 3, 4, 5, 6}));
    CHECK((all.columns["f"] == Column{1, 2, 3, 4, std::nullopt, std::nullopt}));
    CHECK((all.columns["g"] == Column{10, 20, std::nullopt, std::nullopt, std::nullopt, std::nullopt}));
    gl::Options bounded = options;
    bounded.memory_limit = 1 << 20;
    CHECK(collect(gl::Lake::open(base, bounded).read({"g", "f"}, {"y"})).columns == all.columns);
    CHECK((all.columns["y"] == Column{100, 200, 300, 400, std::nullopt, std::nullopt}));

    released = 0;
    gl::Predicate predicate;
    predicate.emplace_back();
    predicate[0].push_back(timestamp_term(GAMMA_LAKE_OP_GT_EQ, {day(2)}));
    predicate[0].push_back(timestamp_term(GAMMA_LAKE_OP_LT_EQ, {day(3)}));
    predicate.emplace_back();
    predicate[1].push_back(timestamp_term(GAMMA_LAKE_OP_IN, {day(6), day(9)}));
    Result some = collect(lake.read({"f", "g"}, {}, std::move(predicate)));
    CHECK(released == 6);
    CHECK(some.columns["timestamp"] == days({2, 3, 6}));
    CHECK((some.columns["f"] == Column{2, 3, std::nullopt}));
    CHECK((some.columns["g"] == Column{20, std::nullopt, std::nullopt}));

    gl::Predicate by_owner;
    by_owner.push_back({});
    by_owner[0].push_back(string_term("owner", GAMMA_LAKE_OP_EQ, "alice"));
    CHECK(collect(lake.feature_metadata(std::move(by_owner))).rows == 1);
    CHECK(collect(lake.latest_features()).rows == 3);
    CHECK(collect(lake.table_metadata()).rows >= 3);
    gl::Predicate late;
    late.push_back({});
    late[0].push_back(timestamp_term(GAMMA_LAKE_OP_GT, {day(4)}));
    CHECK(collect(lake.index(std::move(late))).columns["timestamp"].size() == 2);

    /* Errors carry the status; literals are released anyway. */
    released = 0;
    gl::Predicate unused;
    unused.push_back({});
    unused[0].push_back(timestamp_term(GAMMA_LAKE_OP_GT, {day(1)}));
    try {
        lake.read({"nope"}, {}, std::move(unused));
        CHECK(false);
    } catch (const gl::Error &e) {
        CHECK(e.status() == GAMMA_LAKE_ERR_MISSING_FEATURES && std::strlen(e.what()) > 0);
    }
    CHECK(released == 2);
    try {
        lake.read({"f"}, {"g"});
        CHECK(false);
    } catch (const gl::Error &e) {
        CHECK(e.status() == GAMMA_LAKE_ERR_MISREGISTERED_TARGETS);
    }

    /* A second handle with default options sees the same lake. */
    gl::Lake again = gl::Lake::open(base);
    CHECK(collect(again.read({"f"})).rows == 6);

    gl::Lake moved = std::move(lake);
    try {
        lake.latest_features();
        CHECK(false);
    } catch (const gl::Error &e) {
        CHECK(e.status() == GAMMA_LAKE_ERR_INVALID_ARGUMENT);
    }
    CHECK(collect(moved.read({"f"})).rows == 6);

    /* A backward as-of feature at day 1 carries forward; a sparse one holds day 2 only. */
    gl::AddOptions as_of;
    as_of.signal_type = GAMMA_LAKE_SIGNAL_AS_OF;
    as_of.feature_params = R"({"strategy": "backward"})";
    moved.add(input({1}, {{"a", 1.0}}), as_of);
    gl::AddOptions sparse;
    sparse.signal_type = GAMMA_LAKE_SIGNAL_SPARSE;
    moved.add(input({2}, {{"s", 1.0}}), sparse);
    Result pinned = collect(moved.read_versions({{"a", 0}, {"f", 0}, {"s", 0}}));
    CHECK(pinned.rows == 6);
    CHECK((pinned.columns["a"] == Column{1, 1, 1, 1, 1, 1}));
    CHECK((pinned.columns["f"] == Column{1, 2, 3, 4, std::nullopt, std::nullopt}));
    CHECK((pinned.columns["s"] == Column{std::nullopt, 2, std::nullopt, std::nullopt, std::nullopt, std::nullopt}));
    try {
        moved.read_versions({{"f", 1}});
        CHECK(false);
    } catch (const gl::Error &e) {
        CHECK(e.status() == GAMMA_LAKE_ERR_MISSING_FEATURES);
    }
    /* Annotations belong to the version: a new version of f starts without them. */
    moved.annotate("f", "old f", std::vector<std::string>{"x", "y"});
    std::string first = *texts(moved.describe({"f"}))["table_addr"][0];
    moved.add(input({1, 2}, {{"f", 5.0}}));
    auto described = texts(moved.describe({"g", "f"}));
    CHECK((described["feature_name"] == Texts{"g", "f"}));
    CHECK((described["comment"] == Texts{std::nullopt, std::nullopt}));
    std::string second = *described["table_addr"][1];
    CHECK(second != first);
    moved.annotate("f", "new f", std::vector<std::string>{});
    moved.annotate("f", std::nullopt, std::vector<std::string>{"z"}, first);
    auto notes = texts(moved.annotations({{"f", first}, {"f", second}, {"g", first}}));
    CHECK((notes["comment"] == Texts{"old f", "new f", std::nullopt}));
    CHECK((notes["tags"] == Texts{"1", "0", "0"}));
    CHECK(collect(moved.describe()).rows == 5);
    CHECK(collect(moved.sort_tables()).rows == 0);
    CHECK(moved.primary_sort_key() == "timestamp" && !moved.location().empty());
    try {
        moved.annotate("nope", "x");
        CHECK(false);
    } catch (const gl::Error &e) {
        CHECK(e.status() == GAMMA_LAKE_ERR_MISSING_FEATURES);
    }
}

int main() {
    gl::check_abi();
    CHECK(second_translation_unit() == static_cast<int>(GAMMA_LAKE_ABI_VERSION_MINOR));
    test_term_ownership();

    const char *tmp = std::getenv("TMPDIR");
    std::string base = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") +
                       "/gamma_lake_cpp_XXXXXX";
    CHECK(mkdtemp(base.data()) != nullptr);
    test_lake(base);
    CHECK(std::system(("rm -rf '" + base + "'").c_str()) == 0);
    std::cout << "gamma-lake (C++) ok\n";
    return 0;
}
