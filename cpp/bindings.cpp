#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <cmath>
#include "api.h"

namespace nb = nanobind;
static ExtraEntry parse_entry(nb::handle item) {
    ExtraEntry entry{};
    if (!nb::try_cast(nb::getattr(item, "surface"), entry.surface) || entry.surface.empty())
        throw nb::value_error("surface must be a nonempty string");
    auto pron = nb::getattr(item, "pronunciation");
    if (!nb::try_cast(nb::getattr(item, "reading"), entry.reading) ||
        (!pron.is_none() && !nb::try_cast(pron, entry.pronunciation)))
        throw nb::type_error("reading and pronunciation must be strings");
    if (entry.reading.empty() && !entry.pronunciation.empty())
        throw nb::value_error("a silent entry cannot have a nonempty pronunciation");
    if (!nb::try_cast(nb::getattr(item, "priority"), entry.output.bias) ||
        !std::isfinite(entry.output.bias))
        throw nb::value_error("priority must be a finite float32 value");
    auto embedding = nb::getattr(item, "embedding");
    if (!embedding.is_none() && !nb::try_cast(embedding, entry.output.q))
        throw nb::value_error("embedding must contain 32 integers in [-128, 127]");
    return entry;
}

NB_MODULE(_native, m) {
    nb::class_<Engine>(m, "Engine")
        .def("normalize", &Engine::normalize, nb::call_guard<nb::gil_scoped_release>())
        .def("read", [](Engine &engine, const std::string &text, bool detailed) -> nb::object {
            Output out;
            {
                nb::gil_scoped_release release;
                out = engine.read(text, detailed);
            }
            if (!detailed)
                return nb::cast(out.reading);
            nb::list rows;
            for (const auto &s : out.segments)
                rows.append(
                    nb::make_tuple(s.start, s.end, s.read, s.pronunciation, s.replacement, s.rule));
            return nb::make_tuple(out.normalized, out.reading, rows);
        });
    m.def("load", [](const nb::tuple &parts, nb::iterable extra_entries) {
        std::vector<Bytes> sections;
        for (auto part : parts) {
            auto bytes = nb::cast<nb::bytes>(part);
            sections.emplace_back(static_cast<const uint8_t *>(bytes.data()), bytes.size());
        }
        std::vector<ExtraEntry> extra;
        for (auto item : extra_entries)
            extra.push_back(parse_entry(item));
        nb::gil_scoped_release release;
        YMG_CHECK(sections.size() == 3 || sections.size() == 5);
        return select_backend()(sections, extra);
    });
}
