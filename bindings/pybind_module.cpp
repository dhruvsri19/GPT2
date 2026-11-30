#include "gpt2/gpt2_model.hpp"
#include "gpt2/tokenizer.hpp"

#include <algorithm>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(gpt2_cpp, module) {
  module.doc() = "CPU inference for pretrained GPT-2 using the C++ engine";

  py::class_<gpt2::GenerationOptions>(module, "GenerationOptions")
      .def(py::init<>())
      .def_readwrite("temperature", &gpt2::GenerationOptions::temperature)
      .def_readwrite("top_k", &gpt2::GenerationOptions::top_k)
      .def_readwrite("top_p", &gpt2::GenerationOptions::top_p)
      .def_readwrite("seed", &gpt2::GenerationOptions::seed)
      .def_readwrite("use_cache", &gpt2::GenerationOptions::use_cache);

  py::class_<gpt2::Config>(module, "Config")
      .def_readonly("vocabulary", &gpt2::Config::vocabulary)
      .def_readonly("context", &gpt2::Config::context)
      .def_readonly("width", &gpt2::Config::width)
      .def_readonly("heads", &gpt2::Config::heads)
      .def_readonly("layers", &gpt2::Config::layers)
      .def_readonly("end_token", &gpt2::Config::end_token);

  py::class_<gpt2::BytePairTokenizer>(module, "Tokenizer")
      .def(py::init<const std::string &>(), py::arg("path"))
      .def_property_readonly("vocabulary_size",
                             &gpt2::BytePairTokenizer::vocabulary_size)
      .def_property_readonly("end_token", &gpt2::BytePairTokenizer::end_token)
      .def("encode", &gpt2::BytePairTokenizer::encode, py::arg("text"))
      .def("decode_bytes",
           [](const gpt2::BytePairTokenizer &tokenizer,
              const std::vector<int> &ids) {
             return py::bytes(tokenizer.decode(ids));
           },
           py::arg("ids"))
      .def("decode",
           [](const gpt2::BytePairTokenizer &tokenizer,
              const std::vector<int> &ids) {
             return py::bytes(tokenizer.decode(ids))
                 .attr("decode")("utf-8", "replace");
           },
           py::arg("ids"));

  py::class_<gpt2::Model>(module, "Model")
      .def_static("load", &gpt2::Model::load, py::arg("path"),
                  py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("config", &gpt2::Model::config,
                             py::return_value_policy::reference_internal)
      .def("next_token", &gpt2::Model::next_token, py::arg("ids"),
           py::call_guard<py::gil_scoped_release>())
      .def("generate", &gpt2::Model::generate, py::arg("prompt"),
           py::arg("max_new"), py::arg("options") = gpt2::GenerationOptions{},
           py::call_guard<py::gil_scoped_release>())
      .def("logits",
           [](const gpt2::Model &model, const std::vector<int> &ids) {
             const Tensor logits = [&] {
               const py::gil_scoped_release release;
               return model.logits(ids);
             }();
             py::array_t<float> output({logits.shape[0], logits.shape[1]});
             std::copy(logits.data.begin(), logits.data.end(),
                       output.mutable_data());
             return output;
           },
           py::arg("ids"));
}
