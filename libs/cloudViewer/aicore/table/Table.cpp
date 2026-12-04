// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/table/Table.h"

#include "aicore/table_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"
#include "cloudViewer/aicore/ocr/OcrPrivate.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct TableSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_table_ctx, aicore_table_context_destroy> context{
            nullptr, aicore_table_context_destroy};
};

TableSession::TableSession(const std::string& model_path,
                           const std::string& device,
                           int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    aicore_table_options options{sizeof(options), AICORE_TABLE_ABI_VERSION,
                                 model_path.c_str(), device.c_str(), threads};
    impl_->context.reset(aicore_table_context_create(&options));
    if (!aicore_table_context_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(aicore_table_last_error()));
}

TableSession::~TableSession() = default;

void TableSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

TableResult TableSession::Infer(const aicore_image_view& image,
                                OcrSession* ocr,
                                bool use_layout_regions,
                                float minimum_region_score,
                                uint32_t fallback_region_mask,
                                int cell_join_mode) {
    std::unique_lock<std::mutex> lock(impl_->mutex, std::defer_lock), ocr_lock;
    if (ocr) {
        ocr_lock = std::unique_lock<std::mutex>(ocr->impl_->mutex,
                                                std::defer_lock);
        std::lock(lock, ocr_lock);
    } else
        lock.lock();
    if (!impl_->context || (ocr && !ocr->impl_->context))
        throw std::runtime_error("table or OCR session is closed");
    NativeOwner<aicore_ocr_result, aicore_ocr_result_release> ocr_result(
            nullptr, aicore_ocr_result_release);
    const auto* ocr_context = ocr ? ocr->impl_->context.get() : nullptr;
    if (ocr) {
        ocr_result.reset(aicore_ocr_run(ocr->impl_->context.get(), &image));
        if (!ocr_result)
            throw std::runtime_error(nativeError(aicore_ocr_last_error()));
    }
    aicore_table_run_options options{sizeof(options),
                                     AICORE_TABLE_ABI_VERSION,
                                     use_layout_regions ? 1 : 0,
                                     minimum_region_score,
                                     fallback_region_mask,
                                     cell_join_mode};
    NativeOwner<aicore_table_result, aicore_table_result_release> native(
            aicore_table_run(impl_->context.get(), &image, ocr_context,
                             ocr_result.get(), &options),
            aicore_table_result_release);
    if (!native)
        throw std::runtime_error(nativeError(aicore_table_last_error()));
    TableResult result;
    if (ocr) result.ocr = copyOcr(ocr_context, ocr_result.get());
    const int cells = aicore_table_cell_count(native.get());
    for (int i = 0; i < aicore_table_count(native.get()); ++i) {
        const auto* table = aicore_table_at(native.get(), i);
        if (!table || table->cell_offset < 0 || table->cell_count < 0 ||
            table->cell_offset > cells - table->cell_count)
            throw std::runtime_error("invalid table cell range");
        Table value;
        std::copy_n(table->box, 4, value.box.begin());
        value.rows = table->rows;
        value.columns = table->cols;
        value.layout_region = table->layout_region;
        value.score = table->structure_score;
        value.html = table->html ? table->html : "";
        value.csv = table->csv ? table->csv : "";
        for (int c = 0; c < table->cell_count; ++c) {
            const auto* cell =
                    aicore_table_cell_at(native.get(), table->cell_offset + c);
            if (!cell) throw std::runtime_error("invalid table cell");
            TableCell copy;
            for (int p = 0; p < 4; ++p)
                std::copy_n(cell->quad[p], 2, copy.quad[p].begin());
            std::copy_n(cell->box, 4, copy.box.begin());
            copy.row = cell->row;
            copy.column = cell->col;
            copy.row_span = cell->row_span;
            copy.column_span = cell->col_span;
            copy.ocr_box_count = cell->ocr_box_count;
            copy.text = cell->text ? cell->text : "";
            value.cells.push_back(std::move(copy));
        }
        for (int t = 0; t < table->token_count; ++t) {
            const char* token = aicore_table_token_at(native.get(), i, t);
            value.tokens.emplace_back(token ? token : "");
        }
        result.tables.push_back(std::move(value));
    }
    result.timings = aicore_table_timings(native.get());
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
