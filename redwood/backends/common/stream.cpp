#include "runtime.h"

namespace redwood {
namespace {

const std::string &name(const Json &value) {
    return value.string();
}

bool token_dtype(uint32_t dtype) {
    return dtype != REDWOOD_BOOL && itemsize(dtype) && !redwood_float(dtype);
}

} // namespace

void Runtime::begin_token_stream(TokenSink sink) {
    const auto output = base.at("outputs").find("tokens");
    if (output == nullptr) {
        throw std::invalid_argument("token streaming requires a tokens output");
    }
    const auto &tensor = name(*output);
    const auto &record = buffer(tensor);
    if (record.at("shape").size() != 1 || !token_dtype(dtype_id(name(record.at("dtype"))))) {
        throw std::invalid_argument("token streaming requires a one-dimensional integer tokens output");
    }
    token_stream = TokenStream{std::move(sink), nullptr, tensor, {}, {}, 0, false};

    for (const auto &loop : *active_program) {
        const auto *slots = loop.find("token_stream");
        if (!slots || loop.at("op") != "while" || !slots->is_array() || slots->size() != 2) {
            continue;
        }
        const auto &outputs = loop.at("outputs");
        const auto &tokens = name(outputs.at(slots->at(0).get<size_t>()));
        const auto &length = name(outputs.at(slots->at(1).get<size_t>()));
        const auto &vector = buffer(tokens);
        const auto &counter = buffer(length);
        const auto dtype = dtype_id(name(counter.at("dtype")));
        if (vector.at("shape").size() != 1 || vector.at("dtype") != record.at("dtype") ||
            !counter.at("shape").empty() || !token_dtype(dtype)) {
            return;
        }
        const auto bits = itemsize(dtype) * 8 - !redwood_unsigned(dtype);
        if (vector.at("maximum_shape").at(0).get<uint64_t>() >= (UINT64_MAX >> (64 - bits))) {
            return;
        }
        token_stream.loop = &loop;
        token_stream.buffer = tokens;
        token_stream.length = length;
        return;
    }
}

void Runtime::emit_tokens(const View &tokens, size_t count) {
    const auto stride = tokens.strides.at(0);
    for (size_t index = token_stream.emitted; index < count; ++index) {
        check_cancelled();
        const auto value = redwood_load(tokens.data, index * static_cast<size_t>(stride), tokens.dtype);
        const Json token = redwood_unsigned(tokens.dtype) ? Json(value.u) : Json(value.i);
        token_stream.sink(index, token);
    }
    token_stream.emitted = count;
}

void Runtime::emit_loop_tokens(const Json &instruction) {
    if (token_stream.loop != &instruction) {
        return;
    }
    const auto tokens = view(token_stream.buffer);
    const auto count = scalar_integer(token_stream.length).int64();
    if (count < 0 || count > tokens.shape.at(0)) {
        throw std::runtime_error("generation loop produced an invalid token count");
    }
    const auto size = static_cast<size_t>(count);
    if (token_stream.started &&
        (size < token_stream.emitted || size - token_stream.emitted > 1)) {
        throw std::runtime_error("generation loop must preserve or extend its token prefix by one");
    }
    token_stream.started = true;
    emit_tokens(tokens, size);
}

void Runtime::finish_token_stream() {
    if (!token_stream.sink) {
        return;
    }
    const auto output = view(token_stream.output);
    const auto count = static_cast<size_t>(output.shape.at(0));
    if (token_stream.loop && (!token_stream.started || count != token_stream.emitted)) {
        throw std::runtime_error("streamed token count differs from the model output");
    }
    emit_tokens(output, count);
    token_stream = TokenStream{};
}

} // namespace redwood
