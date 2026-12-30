// Minimal ONNX Runtime C++ runner for Android/Termux ARM64.
// Input binary: uint32 batch_count, uint32 sequence_length, then contiguous
// int64 input_ids, attention_mask, token_type_ids, each [batch, sequence].
// Output binary: uint32 batch_count, uint32 hidden_size, then float32
// attention-mask mean pooled and L2-normalized sentence vectors.

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
void read_exact(std::ifstream& stream, std::vector<T>& values) {
  stream.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(T)));
  if (!stream) throw std::runtime_error("truncated token input file");
}

template <typename T>
void write_exact(std::ofstream& stream, const std::vector<T>& values) {
  stream.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(T)));
  if (!stream) throw std::runtime_error("failed writing embedding output file");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) {
    std::cerr << "usage: android_minilm_onnx_runner MODEL.onnx TOKENS.bin EMBEDDINGS.bin [mean|cls]\n";
    return 2;
  }

  try {
    const std::string model_path = argv[1];
    const std::string token_path = argv[2];
    const std::string output_path = argv[3];
    const std::string pooling = argc == 5 ? argv[4] : "mean";
    if (pooling != "mean" && pooling != "cls") {
      throw std::runtime_error("pooling must be 'mean' or 'cls'");
    }
    std::ifstream token_file(token_path, std::ios::binary);
    if (!token_file) throw std::runtime_error("cannot open token input file");

    uint32_t row_count = 0;
    uint32_t sequence_length = 0;
    token_file.read(reinterpret_cast<char*>(&row_count), sizeof(row_count));
    token_file.read(reinterpret_cast<char*>(&sequence_length), sizeof(sequence_length));
    if (!token_file || row_count == 0 || sequence_length < 2 || sequence_length > 256) {
      throw std::runtime_error("invalid token input header");
    }
    const size_t element_count = static_cast<size_t>(row_count) * sequence_length;
    std::vector<int64_t> all_ids(element_count);
    std::vector<int64_t> all_masks(element_count);
    std::vector<int64_t> all_types(element_count);
    read_exact(token_file, all_ids);
    read_exact(token_file, all_masks);
    read_exact(token_file, all_types);

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "holoneuralese-minilm");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(4);
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    Ort::Session session(env, model_path.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;

    std::vector<std::string> input_names;
    std::vector<const char*> input_name_ptrs;
    for (size_t i = 0; i < session.GetInputCount(); ++i) {
      auto name = session.GetInputNameAllocated(i, allocator);
      input_names.emplace_back(name.get());
    }
    std::vector<std::string> output_names;
    std::vector<const char*> output_name_ptrs;
    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
      auto name = session.GetOutputNameAllocated(i, allocator);
      output_names.emplace_back(name.get());
    }
    if (input_names.empty() || output_names.empty()) {
      throw std::runtime_error("ONNX model has no inputs or outputs");
    }
    for (const auto& name : input_names) {
      if (name != "input_ids" && name != "attention_mask" && name != "token_type_ids") {
        throw std::runtime_error("unsupported ONNX input: " + name);
      }
    }
    for (const auto& name : input_names) input_name_ptrs.push_back(name.c_str());
    for (const auto& name : output_names) output_name_ptrs.push_back(name.c_str());

    constexpr uint32_t batch_size = 32;
    uint32_t hidden_size = 0;
    std::vector<float> embeddings(static_cast<size_t>(row_count) * 384, 0.0f);
    const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    for (uint32_t batch_start = 0; batch_start < row_count; batch_start += batch_size) {
      const uint32_t batch_count = std::min(batch_size, row_count - batch_start);
      const size_t batch_elements = static_cast<size_t>(batch_count) * sequence_length;
      std::vector<int64_t> batch_ids(
          all_ids.begin() + static_cast<size_t>(batch_start) * sequence_length,
          all_ids.begin() + static_cast<size_t>(batch_start + batch_count) * sequence_length);
      std::vector<int64_t> batch_masks(
          all_masks.begin() + static_cast<size_t>(batch_start) * sequence_length,
          all_masks.begin() + static_cast<size_t>(batch_start + batch_count) * sequence_length);
      std::vector<int64_t> batch_types(
          all_types.begin() + static_cast<size_t>(batch_start) * sequence_length,
          all_types.begin() + static_cast<size_t>(batch_start + batch_count) * sequence_length);
      const std::vector<int64_t> shape{static_cast<int64_t>(batch_count),
                                       static_cast<int64_t>(sequence_length)};
      std::vector<Ort::Value> inputs;
      inputs.reserve(input_names.size());
      for (const auto& name : input_names) {
        if (name == "input_ids") {
          inputs.emplace_back(Ort::Value::CreateTensor<int64_t>(
              memory, batch_ids.data(), batch_elements, shape.data(), shape.size()));
        } else if (name == "attention_mask") {
          inputs.emplace_back(Ort::Value::CreateTensor<int64_t>(
              memory, batch_masks.data(), batch_elements, shape.data(), shape.size()));
        } else {
          inputs.emplace_back(Ort::Value::CreateTensor<int64_t>(
              memory, batch_types.data(), batch_elements, shape.data(), shape.size()));
        }
      }

      auto outputs = session.Run(Ort::RunOptions{nullptr}, input_name_ptrs.data(), inputs.data(),
                                 inputs.size(), output_name_ptrs.data(), 1);
      if (outputs.empty() || !outputs[0].IsTensor()) {
        throw std::runtime_error("ONNX output is not a tensor");
      }
      const auto info = outputs[0].GetTensorTypeAndShapeInfo();
      const auto output_shape = info.GetShape();
      if (output_shape.size() != 3 || output_shape[0] != batch_count ||
          output_shape[1] != sequence_length) {
        throw std::runtime_error("unexpected ONNX output shape");
      }
      const uint32_t current_hidden = static_cast<uint32_t>(output_shape[2]);
      if (hidden_size != 0 && hidden_size != current_hidden) {
        throw std::runtime_error("ONNX hidden size changed between batches");
      }
      hidden_size = current_hidden;
      if (embeddings.size() != static_cast<size_t>(row_count) * hidden_size) {
        embeddings.assign(static_cast<size_t>(row_count) * hidden_size, 0.0f);
      }

      const float* hidden = outputs[0].GetTensorData<float>();
      for (uint32_t b = 0; b < batch_count; ++b) {
        float* destination = embeddings.data() +
                             static_cast<size_t>(batch_start + b) * hidden_size;
        int64_t valid_tokens = 0;
        if (pooling == "cls") {
          if (batch_masks[static_cast<size_t>(b) * sequence_length] == 0) {
            throw std::runtime_error("CLS token is masked");
          }
          const float* token = hidden + static_cast<size_t>(b) * sequence_length * hidden_size;
          std::copy(token, token + hidden_size, destination);
          valid_tokens = 1;
        } else {
          for (uint32_t t = 0; t < sequence_length; ++t) {
            const size_t mask_index = static_cast<size_t>(b) * sequence_length + t;
            if (batch_masks[mask_index] == 0) continue;
            ++valid_tokens;
            const float* token = hidden + mask_index * hidden_size;
            for (uint32_t h = 0; h < hidden_size; ++h) destination[h] += token[h];
          }
        }
        if (valid_tokens == 0) throw std::runtime_error("sentence has no valid tokens");
        double norm_sq = 0.0;
        for (uint32_t h = 0; h < hidden_size; ++h) {
          if (pooling == "mean") destination[h] /= static_cast<float>(valid_tokens);
          norm_sq += static_cast<double>(destination[h]) * destination[h];
        }
        const float inverse_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
        for (uint32_t h = 0; h < hidden_size; ++h) destination[h] *= inverse_norm;
      }
    }

    std::ofstream output_file(output_path, std::ios::binary);
    if (!output_file) throw std::runtime_error("cannot open embedding output file");
    output_file.write(reinterpret_cast<const char*>(&row_count), sizeof(row_count));
    output_file.write(reinterpret_cast<const char*>(&hidden_size), sizeof(hidden_size));
    write_exact(output_file, embeddings);
    std::cerr << "embedded " << row_count << " rows, d=" << hidden_size
              << ", pooling=" << pooling << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
