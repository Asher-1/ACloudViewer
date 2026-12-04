// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/table/table.h"

#include "cloudViewer/aicore/ocr/Ocr.h"
#include "cloudViewer/aicore/table/Table.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_table_Table(pybind11::module& ai) {
    py::class_<aicore::TableCell>(ai, "TableCell")
            .def_readonly("quad", &aicore::TableCell::quad)
            .def_readonly("box", &aicore::TableCell::box)
            .def_readonly("row", &aicore::TableCell::row)
            .def_readonly("column", &aicore::TableCell::column)
            .def_readonly("row_span", &aicore::TableCell::row_span)
            .def_readonly("column_span", &aicore::TableCell::column_span)
            .def_readonly("ocr_box_count", &aicore::TableCell::ocr_box_count)
            .def_readonly("text", &aicore::TableCell::text);

    py::class_<aicore::Table>(ai, "Table")
            .def_readonly("box", &aicore::Table::box)
            .def_readonly("rows", &aicore::Table::rows)
            .def_readonly("columns", &aicore::Table::columns)
            .def_readonly("layout_region", &aicore::Table::layout_region)
            .def_readonly("score", &aicore::Table::score)
            .def_readonly("cells", &aicore::Table::cells)
            .def_readonly("tokens", &aicore::Table::tokens)
            .def_readonly("html", &aicore::Table::html)
            .def_readonly("csv", &aicore::Table::csv);

    py::class_<aicore::TableResult>(ai, "TableResult")
            .def_readonly("tables", &aicore::TableResult::tables)
            .def_readonly("ocr", &aicore::TableResult::ocr)
            .def_readonly("timings", &aicore::TableResult::timings);

    auto tablesession = py::class_<aicore::TableSession>(ai, "TableSession");

    tablesession.def(py::init<const std::string&, const std::string&, int>(),
                     "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                     py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(tablesession);

    tablesession.def(
            "infer",
            [](aicore::TableSession& session, py::array image,
               aicore::OcrSession* ocr, bool layout, float minimum_score,
               uint32_t fallback, int join_mode) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Infer(input.view(), ocr, layout, minimum_score,
                                     fallback, join_mode);
            },
            "image"_a, "ocr"_a = nullptr, "use_layout_regions"_a = false,
            "minimum_region_score"_a = 0, "fallback_region_mask"_a = 0,
            "cell_join_mode"_a = 0);
}

}  // namespace cloudViewer
