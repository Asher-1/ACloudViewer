set(layout_dir ${CMAKE_CURRENT_SOURCE_DIR}/../../app)
set(layout_sources)
foreach(component ecvMultiViewWidget ecvTabbedMultiViewWidget ecvSpreadSheetView
    ecvPythonView ecvPythonCodeEditor ecvPythonSyntaxHighlighter)
    list(APPEND layout_sources ${layout_dir}/${component}.cpp ${layout_dir}/${component}.h)
endforeach()
add_executable(benchmarks_multiview Main.cpp MultiViewBench.cpp ${layout_sources})
set_target_properties(benchmarks_multiview PROPERTIES AUTOMOC ON)
target_compile_definitions(benchmarks_multiview PRIVATE QT_USE_QSTRINGBUILDER)
target_include_directories(benchmarks_multiview PRIVATE ${layout_dir}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../libs/VtkEngine
    ${CMAKE_CURRENT_SOURCE_DIR}/../../libs/CVPluginAPI/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../libs/CVAppCommon/include)
target_link_libraries(benchmarks_multiview PRIVATE QVTK_ENGINE_LIB CV_DB_LIB
    CVCoreLib 3rdparty_vtk Qt::Core Qt::Gui Qt::Widgets Qt::Network Qt::OpenGL
    benchmark::benchmark cloudviewer_benchmark_utilities)
if(USE_QT6)
    target_link_libraries(benchmarks_multiview PRIVATE Qt::OpenGLWidgets)
endif()
cloudviewer_set_benchmark_runtime_layout(benchmarks_multiview)
cloudviewer_add_benchmark(NAME multiview_cpp_micro SUITE multiview KIND micro
    COMMAND benchmarks_multiview
    LABELS cpp google-benchmark graphics multiview layout
    DESCRIPTION "Multi-view render window split/close, synchronized rendering, camera-link, and cross-view selection benchmarks")
