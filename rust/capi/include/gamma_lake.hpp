/*
 * gamma-lake C++ wrapper over the C ABI in gamma_lake.h. Header-only, C++17.
 *
 * Arrow data crosses the API through the Arrow C data and stream interfaces, so callers
 * that use Arrow C++ convert with arrow::ImportRecordBatchReader / ExportRecordBatchReader
 * (and arrow::ExportArray for predicate literals).
 *
 * Ownership follows the C ABI: every Stream, Schema and Predicate passed in is consumed,
 * whether the call succeeds or throws. Arrow callbacks of objects passed in must not throw.
 * The thread-safety rules of gamma_lake.h apply.
 */
#ifndef GAMMA_LAKE_HPP
#define GAMMA_LAKE_HPP

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gamma_lake.h"

namespace gamma_lake {

/* A gamma_lake_* call failed; status() is one of the GAMMA_LAKE_ERR_* codes. */
class Error : public std::runtime_error {
  public:
    Error(int32_t status, const std::string &message)
        : std::runtime_error(message), status_(status) {}
    int32_t status() const noexcept { return status_; }

  private:
    int32_t status_;
};

/* Reading an Arrow stream failed; code() is the errno value the stream returned. */
class StreamError : public std::runtime_error {
  public:
    StreamError(int code, const std::string &message)
        : std::runtime_error(message), code_(code) {}
    int code() const noexcept { return code_; }

  private:
    int code_;
};

namespace detail {

inline void check(int32_t status) {
    if (status != GAMMA_LAKE_OK) {
        throw Error(status, gamma_lake_last_error());
    }
}

inline const char *c_str(const std::optional<std::string> &value) noexcept {
    return value ? value->c_str() : nullptr;
}

/* Move-only owner of an Arrow C struct (ArrowSchema, ArrowArray or ArrowArrayStream). An
 * owner is empty when the struct's release member is NULL. */
template <class T> class Owner {
  public:
    Owner() noexcept : raw_{} {}
    /* Takes ownership of raw and marks it released. */
    explicit Owner(T &&raw) noexcept : raw_(raw) { raw.release = nullptr; }
    Owner(Owner &&other) noexcept : raw_(other.raw_) { other.raw_.release = nullptr; }
    Owner &operator=(Owner &&other) noexcept {
        if (this != &other) {
            reset();
            raw_ = other.raw_;
            other.raw_.release = nullptr;
        }
        return *this;
    }
    Owner(const Owner &) = delete;
    Owner &operator=(const Owner &) = delete;
    ~Owner() { reset(); }

    T *get() noexcept { return &raw_; }
    const T *get() const noexcept { return &raw_; }
    /* Hands the struct back to the caller, who must release it, and leaves this empty. */
    T release() noexcept {
        T out = raw_;
        raw_.release = nullptr;
        return out;
    }
    explicit operator bool() const noexcept { return raw_.release != nullptr; }

  private:
    void reset() noexcept {
        if (raw_.release != nullptr) {
            raw_.release(&raw_);
            raw_.release = nullptr;
        }
    }

    T raw_;
};

} // namespace detail

using Schema = detail::Owner<ArrowSchema>;
using Array = detail::Owner<ArrowArray>;

/* Owner of an ArrowArrayStream. */
class Stream : public detail::Owner<ArrowArrayStream> {
  public:
    using Owner::Owner;

    Schema schema() {
        ArrowArrayStream *raw = live();
        ArrowSchema out{};
        if (int code = raw->get_schema(raw, &out)) {
            fail(code);
        }
        return Schema(std::move(out));
    }

    /* The next batch as a struct array, or an empty Array at the end of the stream. */
    Array next() {
        ArrowArrayStream *raw = live();
        ArrowArray out{};
        if (int code = raw->get_next(raw, &out)) {
            fail(code);
        }
        return Array(std::move(out));
    }

  private:
    ArrowArrayStream *live() {
        if (!*this) {
            throw std::logic_error("gamma_lake::Stream is empty");
        }
        return get();
    }

    [[noreturn]] void fail(int code) {
        const char *message = get()->get_last_error(get());
        throw StreamError(code, message != nullptr ? message : "Arrow stream error");
    }
};

/* One comparison of a column with literal values held in a single Arrow array. IS_NULL and
 * IS_NOT_NULL take no values. */
class Term {
  public:
    Term(std::string column, int32_t op) : column_(std::move(column)), op_(op) {}
    Term(std::string column, int32_t op, Array values, Schema values_schema)
        : column_(std::move(column)), op_(op), values_(std::move(values)),
          values_schema_(std::move(values_schema)) {}

    /* C view pointing into this term; valid while the term is neither moved nor destroyed. */
    GammaLakeTerm view() noexcept {
        return GammaLakeTerm{column_.c_str(), op_, values_ ? values_.get() : nullptr,
                             values_schema_ ? values_schema_.get() : nullptr};
    }

  private:
    std::string column_;
    int32_t op_;
    Array values_;
    Schema values_schema_;
};

/* AND of terms. */
using Conjunction = std::vector<Term>;
/* OR of conjunctions; empty matches every row. */
using Predicate = std::vector<Conjunction>;

/* Options of Lake::open and Lake::create; unset values take the defaults of gamma_lake.h. */
struct Options {
    std::optional<std::string> primary_sort_key;
    std::optional<std::string> index_path;
    std::optional<std::string> feature_metadata_path;
    std::optional<std::string> table_metadata_path;
    std::optional<std::string> transaction_log_path;
    std::optional<std::string> table_name_prefix;
    std::optional<std::string> compression;
    uint64_t target_file_size = 0; /* 0: default */
    uint64_t batch_size = 0;       /* 0: default */
    bool validate = false;
    uint64_t memory_limit = 0; /* 0: sort in memory; see gamma_lake.h */
    /* Object store options such as "AWS_REGION"; see gamma_lake.h. */
    std::map<std::string, std::string> storage_options;

    /* The C struct for some Options, with the arrays it points to. Valid while the Options
     * it was made from are alive and unchanged; neither copyable nor movable. */
    class CView {
      public:
        explicit CView(const Options &options) {
            for (const auto &[key, value] : options.storage_options) {
                keys_.push_back(key.c_str());
                values_.push_back(value.c_str());
            }
            raw_.struct_size = sizeof(raw_);
            raw_.primary_sort_key = detail::c_str(options.primary_sort_key);
            raw_.index_path = detail::c_str(options.index_path);
            raw_.feature_metadata_path = detail::c_str(options.feature_metadata_path);
            raw_.table_metadata_path = detail::c_str(options.table_metadata_path);
            raw_.transaction_log_path = detail::c_str(options.transaction_log_path);
            raw_.table_name_prefix = detail::c_str(options.table_name_prefix);
            raw_.compression = detail::c_str(options.compression);
            raw_.target_file_size = options.target_file_size;
            raw_.batch_size = options.batch_size;
            raw_.validate = options.validate ? 1 : 0;
            raw_.storage_option_keys = keys_.data();
            raw_.storage_option_values = values_.data();
            raw_.n_storage_options = keys_.size();
            raw_.memory_limit = options.memory_limit;
        }
        CView(const CView &) = delete;
        CView &operator=(const CView &) = delete;

        const GammaLakeOptions *get() const noexcept { return &raw_; }

      private:
        std::vector<const char *> keys_;
        std::vector<const char *> values_;
        GammaLakeOptions raw_{};
    };

    /* C view of these options; see CView. */
    CView to_c() const { return CView(*this); }
};

/* Options of Lake::add. */
struct AddOptions {
    std::optional<std::string> owner;
    int32_t signal_type = GAMMA_LAKE_SIGNAL_FEATURE;
    int32_t overlap_mode = GAMMA_LAKE_OVERLAP_COPY;
    std::optional<std::string> feature_params; /* JSON object */
    /* Fail instead of adding keys to the index; see GammaLakeAddOptions. */
    bool reject_new_index_values = false;

    GammaLakeAddOptions to_c() const noexcept {
        GammaLakeAddOptions out{};
        out.struct_size = sizeof(out);
        out.owner = detail::c_str(owner);
        out.signal_type = signal_type;
        out.overlap_mode = overlap_mode;
        out.feature_params = detail::c_str(feature_params);
        out.reject_new_index_values = reject_new_index_values ? 1 : 0;
        return out;
    }
};

namespace detail {

/* Calls call(const GammaLakePredicate *) with a C view of predicate. The terms keep owning
 * their literals until the C call consumes them, so they are released even if building the
 * view throws. */
template <class Call> auto with_predicate(Predicate &predicate, Call &&call) {
    if (predicate.empty()) {
        return call(nullptr);
    }
    std::vector<std::vector<GammaLakeTerm>> terms;
    terms.reserve(predicate.size());
    std::vector<GammaLakeConjunction> conjunctions;
    conjunctions.reserve(predicate.size());
    for (Conjunction &conjunction : predicate) {
        std::vector<GammaLakeTerm> views;
        views.reserve(conjunction.size());
        for (Term &term : conjunction) {
            views.push_back(term.view());
        }
        terms.push_back(std::move(views));
        conjunctions.push_back(GammaLakeConjunction{terms.back().data(), terms.back().size()});
    }
    GammaLakePredicate view{conjunctions.data(), conjunctions.size()};
    return call(&view);
}

inline std::vector<const char *> c_strs(const std::vector<std::string> &values) {
    std::vector<const char *> out;
    out.reserve(values.size());
    for (const std::string &value : values) {
        out.push_back(value.c_str());
    }
    return out;
}

} // namespace detail

/* Throws unless the loaded library serves the C ABI this header was written for. */
inline void check_abi() {
    if (!gamma_lake_abi_header_compatible()) {
        uint32_t major = 0, minor = 0, patch = 0;
        gamma_lake_abi_version(&major, &minor, &patch);
        throw Error(GAMMA_LAKE_ERR_UNSUPPORTED,
                    "the library implements C ABI " + std::to_string(major) + "." +
                        std::to_string(minor) + ", which does not serve this header's " +
                        std::to_string(GAMMA_LAKE_ABI_VERSION_MAJOR) + "." +
                        std::to_string(GAMMA_LAKE_ABI_VERSION_MINOR));
    }
}

/* An open lake. Move-only; methods of a moved-from lake throw Error. */
class Lake {
  public:
    static Lake open(const std::string &base_path, const Options &options = {}) {
        const Options::CView raw = options.to_c();
        GammaLake *out = nullptr;
        detail::check(gamma_lake_open_with_options(base_path.c_str(), raw.get(), &out));
        return Lake(out);
    }

    /* Creates the metadata and index tables, or opens the lake if they exist. index_schema
     * holds the sort keys. */
    static Lake create(const std::string &base_path, Schema index_schema,
                       const Options &options = {}) {
        const Options::CView raw = options.to_c();
        GammaLake *out = nullptr;
        detail::check(gamma_lake_create_with_options(base_path.c_str(), raw.get(),
                                                     index_schema.get(), &out));
        return Lake(out);
    }

    Lake(Lake &&other) noexcept : lake_(std::exchange(other.lake_, nullptr)) {}
    Lake &operator=(Lake &&other) noexcept {
        if (this != &other) {
            gamma_lake_close(lake_);
            lake_ = std::exchange(other.lake_, nullptr);
        }
        return *this;
    }
    Lake(const Lake &) = delete;
    Lake &operator=(const Lake &) = delete;
    ~Lake() { gamma_lake_close(lake_); }

    /* Where the lake's tables are: a local directory or URL. */
    std::string location() const { return checked(gamma_lake_location(lake_)); }

    std::string primary_sort_key() const { return checked(gamma_lake_primary_sort_key(lake_)); }

    /* The index schema, whose fields are the sort keys. */
    Schema sort_keys() const {
        ArrowSchema out{};
        detail::check(gamma_lake_sort_keys(lake_, &out));
        return Schema(std::move(out));
    }

    Stream feature_metadata(Predicate predicate = {}) const {
        return detail::with_predicate(predicate, [this](const GammaLakePredicate *p) {
            ArrowArrayStream out{};
            detail::check(gamma_lake_feature_metadata(lake_, p, &out));
            return Stream(std::move(out));
        });
    }

    Stream latest_features() const {
        ArrowArrayStream out{};
        detail::check(gamma_lake_latest_features(lake_, &out));
        return Stream(std::move(out));
    }

    Stream table_metadata(Predicate predicate = {}) const {
        return detail::with_predicate(predicate, [this](const GammaLakePredicate *p) {
            ArrowArrayStream out{};
            detail::check(gamma_lake_table_metadata(lake_, p, &out));
            return Stream(std::move(out));
        });
    }

    /* One row per state of each write; see gamma_lake_transaction_log. */
    Stream transaction_log(Predicate predicate = {}) const {
        return detail::with_predicate(predicate, [this](const GammaLakePredicate *p) {
            ArrowArrayStream out{};
            detail::check(gamma_lake_transaction_log(lake_, p, &out));
            return Stream(std::move(out));
        });
    }

    Stream index(Predicate predicate = {}) const {
        return detail::with_predicate(predicate, [this](const GammaLakePredicate *p) {
            ArrowArrayStream out{};
            detail::check(gamma_lake_index(lake_, p, &out));
            return Stream(std::move(out));
        });
    }

    /* See gamma_lake_read: features and targets aligned to the index rows matching
     * predicate, which may only reference sort keys. */
    Stream read(const std::vector<std::string> &features,
                const std::vector<std::string> &targets = {}, Predicate predicate = {}) const {
        std::vector<const char *> f = detail::c_strs(features);
        std::vector<const char *> t = detail::c_strs(targets);
        return detail::with_predicate(predicate, [&](const GammaLakePredicate *p) {
            ArrowArrayStream out{};
            detail::check(gamma_lake_read(lake_, f.data(), f.size(), t.data(), t.size(), p, &out));
            return Stream(std::move(out));
        });
    }

    /* See gamma_lake_read_versions: each feature at the paired version. */
    Stream read_versions(const std::vector<std::pair<std::string, int64_t>> &features,
                         Predicate predicate = {}) const {
        std::vector<std::string> names;
        std::vector<int64_t> versions;
        for (const auto &[name, version] : features) {
            names.push_back(name);
            versions.push_back(version);
        }
        std::vector<const char *> f = detail::c_strs(names);
        return detail::with_predicate(predicate, [&](const GammaLakePredicate *p) {
            ArrowArrayStream out{};
            detail::check(gamma_lake_read_versions(lake_, f.data(), versions.data(), f.size(), p,
                                                   &out));
            return Stream(std::move(out));
        });
    }

    /* See gamma_lake_annotations: the comment and tags of each (feature, table_addr). */
    Stream annotations(const std::vector<std::pair<std::string, std::string>> &features) const {
        std::vector<std::string> names;
        std::vector<std::string> addrs;
        for (const auto &[name, addr] : features) {
            names.push_back(name);
            addrs.push_back(addr);
        }
        std::vector<const char *> f = detail::c_strs(names);
        std::vector<const char *> a = detail::c_strs(addrs);
        ArrowArrayStream out{};
        detail::check(gamma_lake_annotations(lake_, f.data(), a.data(), f.size(), &out));
        return Stream(std::move(out));
    }

    /* See gamma_lake_describe: latest metadata with comments and tags; all when empty. */
    Stream describe(const std::vector<std::string> &features = {}) const {
        std::vector<const char *> f = detail::c_strs(features);
        ArrowArrayStream out{};
        detail::check(gamma_lake_describe(lake_, f.data(), f.size(), &out));
        return Stream(std::move(out));
    }

    /* See gamma_lake_annotate. std::nullopt keeps the stored comment or tags; table_addr
     * selects an older version. */
    void annotate(const std::string &feature_name, const std::optional<std::string> &comment,
                  const std::optional<std::vector<std::string>> &tags = std::nullopt,
                  const std::optional<std::string> &table_addr = std::nullopt) const {
        static const char *const no_tags[1] = {nullptr};
        std::vector<const char *> t = tags ? detail::c_strs(*tags) : std::vector<const char *>{};
        const char *const *tags_ptr = !tags ? nullptr : t.empty() ? no_tags : t.data();
        detail::check(gamma_lake_annotate(lake_, feature_name.c_str(), detail::c_str(table_addr),
                                          detail::c_str(comment), tags_ptr, t.size()));
    }

    /* Restores the lake to how it was at at_micros since the Unix epoch; see
     * gamma_lake_restore. */
    void restore(int64_t at_micros) const { detail::check(gamma_lake_restore(lake_, at_micros)); }

    /* Rewrites the tables a scan in key order does not return in key order and returns their
     * addresses as column table_addr; see gamma_lake_sort_tables. */
    Stream sort_tables() const {
        ArrowArrayStream out{};
        detail::check(gamma_lake_sort_tables(lake_, &out));
        return Stream(std::move(out));
    }

    /* Adds the non-key columns of input as features or targets; see gamma_lake_add. */
    void add(Stream input, const AddOptions &options = {}) const {
        GammaLakeAddOptions raw = options.to_c();
        detail::check(gamma_lake_add(lake_, input.get(), &raw));
    }

    /* Adds the sort keys of input to the index without features. */
    void add_index_rows(Stream input) const {
        detail::check(gamma_lake_add_index_rows(lake_, input.get()));
    }

  private:
    explicit Lake(GammaLake *lake) noexcept : lake_(lake) {}

    static std::string checked(const char *value) {
        if (value == nullptr) {
            throw Error(GAMMA_LAKE_ERR_INVALID_ARGUMENT, "the lake was moved from");
        }
        return value;
    }

    GammaLake *lake_;
};

} // namespace gamma_lake

#endif /* GAMMA_LAKE_HPP */
