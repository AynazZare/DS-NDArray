#include <algorithm>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>
using namespace std;

template <typename T>
class NDArray {
public:
    using Index = vector<long long>;       // one (signed) index per dimension

    // shape = size of every dimension, e.g. {2, 3, 4} is a 2 x 3 x 4 array
    explicit NDArray(const vector<size_t>& shape, const T& initial = T())
        : shape_(shape), strides_(shape.size(), 0), size_(0) {
        if (shape_.empty())
            throw invalid_argument("NDArray: shape must have at least one dimension");

        // Row-major strides, computed from the last dimension to the first:
        //   stride[N-1] = 1,   stride[k] = stride[k+1] * shape[k+1]
        size_t total = 1;
        for (size_t k = shape_.size(); k-- > 0; ) {
            if (shape_[k] == 0)
                throw invalid_argument("NDArray: dimension " + to_string(k) +
                                       " has size 0");
            strides_[k] = total;
            if (total > numeric_limits<size_t>::max() / shape_[k])
                throw length_error("NDArray: total number of elements is too large");
            total *= shape_[k];
        }
        size_ = total;

        data_.reset(new T[size_]);         // the ONLY place where elements are stored
        fill(data_.get(), data_.get() + size_, initial);
    }

    NDArray(const NDArray&) = delete;
    NDArray& operator=(const NDArray&) = delete;
    // move: the source becomes an empty (unusable) array; using it later throws
    NDArray(NDArray&& o) noexcept
        : shape_(move(o.shape_)), strides_(move(o.strides_)),
          size_(o.size_), data_(move(o.data_)) {
        o.shape_.clear(); o.strides_.clear(); o.size_ = 0;
    }
    NDArray& operator=(NDArray&& o) noexcept {
        if (this != &o) {
            shape_ = move(o.shape_);
            strides_ = move(o.strides_);
            size_ = o.size_;
            data_ = move(o.data_);
            o.shape_.clear(); o.strides_.clear(); o.size_ = 0;
        }
        return *this;
    }

    // the two main operations
    void assign(const Index& idx, const T& value) {
        data_[offset(idx)] = value;
    }

    const T& read(const Index& idx) const {
        return data_[offset(idx)];
    }

    // offset / address computation
    // offset = idx[0]*stride[0] + idx[1]*stride[1] + ... + idx[N-1]*stride[N-1]
    size_t offset(const Index& idx) const {
        if (idx.size() != shape_.size())
            throw invalid_argument("NDArray: expected " + to_string(shape_.size()) +
                                   " indices but got " + to_string(idx.size()));
        size_t off = 0;
        for (size_t k = 0; k < shape_.size(); k++) {
            if (idx[k] < 0 || static_cast<size_t>(idx[k]) >= shape_[k])
                throw out_of_range("NDArray: index " + to_string(idx[k]) +
                                   " in dimension " + to_string(k) +
                                   " is outside [0, " + to_string(shape_[k] - 1) + "]");
            off += static_cast<size_t>(idx[k]) * strides_[k];
        }
        return off;
    }

    // address = base address + offset * sizeof(T)
    const T* addressOf(const Index& idx) const {
        return data_.get() + offset(idx);
    }

    // information
    size_t ndim() const { return shape_.size(); }
    size_t size() const { return size_; }
    const vector<size_t>& shape() const { return shape_; }
    const vector<size_t>& strides() const { return strides_; }

private:
    vector<size_t> shape_;                 // metadata: size of each dimension
    vector<size_t> strides_;               // metadata: elements to skip per step
    size_t size_;                          // metadata: total number of elements
    unique_ptr<T[]> data_;                 // flat array: stores ONLY the elements
};
template <typename F>
void expectError(const string& title, F action) {
    try {
        action();
        cout << title << " -> no error (unexpected)\n";
    } catch (const exception& e) {
        cout << title << " -> " << e.what() << '\n';
    }
}

int main() {
    NDArray<int> a({2, 3, 4});             // 3-D array, 24 elements, all 0
    cout << "ndim = " << a.ndim() << ", size = " << a.size() << ", strides = ";
    for (size_t s : a.strides()) cout << s << ' ';
    cout << '\n';

    for (long long i = 0; i < 2; i++)
        for (long long j = 0; j < 3; j++)
            for (long long k = 0; k < 4; k++)
                a.assign({i, j, k}, static_cast<int>(100 * i + 10 * j + k));

    cout << "a[1][2][3] = " << a.read({1, 2, 3}) << '\n';
    cout << "a[0][1][2] = " << a.read({0, 1, 2}) << '\n';
    cout << "offset(1,2,3) = " << a.offset({1, 2, 3}) << '\n';

    const char* base = reinterpret_cast<const char*>(a.addressOf({0, 0, 0}));
    const char* p    = reinterpret_cast<const char*>(a.addressOf({1, 2, 3}));
    cout << "byte distance = " << (p - base) << " (= 23 * " << sizeof(int) << ")\n";

    NDArray<double> m({2, 2}, 1.5);        // 2-D array of double, initial value 1.5
    m.assign({1, 1}, 9.25);
    cout << "m[0][0] = " << m.read({0, 0}) << ", m[1][1] = " << m.read({1, 1}) << '\n';

    NDArray<int> t({2, 2, 2, 2});          // 4-D array
    t.assign({1, 1, 1, 1}, 7);
    cout << "t[1][1][1][1] = " << t.read({1, 1, 1, 1})
         << ", offset = " << t.offset({1, 1, 1, 1}) << '\n';

    NDArray<int> moved(move(t));           // t is now empty
    cout << "moved[1][1][1][1] = " << moved.read({1, 1, 1, 1}) << '\n';
    expectError("read on moved-from",  [&] { t.read({0, 0, 0, 0}); });

    expectError("read({1, 2})",        [&] { a.read({1, 2}); });
    expectError("read({2, 0, 0})",     [&] { a.read({2, 0, 0}); });
    expectError("assign({0, -1, 0})",  [&] { a.assign({0, -1, 0}, 5); });
    expectError("NDArray({3, 0})",     [] { NDArray<int> bad({3, 0}); });
    expectError("NDArray({})",         [] { NDArray<int> bad(vector<size_t>{}); });
    return 0;
}
