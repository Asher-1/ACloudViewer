cmake_minimum_required(VERSION 3.16)

if(NOT DEFINED SOURCE_DIR OR NOT IS_DIRECTORY "${SOURCE_DIR}")
    message(FATAL_ERROR "Cork MSVC patch requires an existing SOURCE_DIR")
endif()

set(_topology_file "${SOURCE_DIR}/cork/mesh/mesh.topoCache.tpp")
set(_intersection_file "${SOURCE_DIR}/cork/mesh/mesh.isct.tpp")
foreach(_file IN ITEMS "${_topology_file}" "${_intersection_file}")
    if(NOT EXISTS "${_file}")
        message(FATAL_ERROR "Cork MSVC patch source is missing: ${_file}")
    endif()
endforeach()

file(READ "${_topology_file}" _topology_source)
file(READ "${_intersection_file}" _intersection_source)

# Cork enables the TopoTri stream overload only under
# SUPPORT_TOPO_STREAM_OPERATORS. Print the stable triangle reference instead.
set(_topology_before "cout << \" \" << t << \": \" << *t << endl;")
set(_topology_after "cout << \" \" << t << \": ref(\" << t->ref << \")\" << endl;")
set(_mesh_null_before "if (!mesh)")
set(_mesh_null_after "if (!TopoCache::mesh)")
# IsctProblem inherits this member from a dependent base. MSVC needs its owner
# qualified at each use.
set(_mesh_size_before "size_t N = mesh->verts.size();")
set(_mesh_size_after "size_t N = TopoCache::mesh->verts.size();")
set(_mesh_position_before "Vec3d raw = mesh->verts[v->ref].pos;")
set(_mesh_position_after "Vec3d raw = TopoCache::mesh->verts[v->ref].pos;")
set(_vertex_iteration_before "for (Vptr v = verts.getFirst(); v != NULL; v = verts.getNext(v))")
set(_vertex_iteration_after "for (Vptr v = TopoCache::verts.getFirst(); v != NULL; v = TopoCache::verts.getNext(v))")

function(cork_count_occurrences source needle output)
    string(REPLACE "${needle}" "" _without_needle "${source}")
    string(LENGTH "${source}" _source_length)
    string(LENGTH "${_without_needle}" _without_length)
    string(LENGTH "${needle}" _needle_length)
    if(_needle_length EQUAL 0)
        message(FATAL_ERROR "Cork patch contains an empty source anchor")
    endif()
    math(EXPR _count "(${_source_length} - ${_without_length}) / ${_needle_length}")
    set(${output} "${_count}" PARENT_SCOPE)
endfunction()

function(cork_source_state source before after expected_before_after description output)
    cork_count_occurrences("${source}" "${before}" _before_count)
    cork_count_occurrences("${source}" "${after}" _after_count)
    math(EXPR _expected_patched_after "${expected_before_after} + 1")
    if(_before_count EQUAL 1 AND _after_count EQUAL expected_before_after)
        set(${output} original PARENT_SCOPE)
    elseif(_before_count EQUAL 0 AND _after_count EQUAL _expected_patched_after)
        set(${output} patched PARENT_SCOPE)
    else()
        message(FATAL_ERROR
            "Cork ${description} source is modified or ambiguous "
            "(before=${_before_count}, after=${_after_count})")
    endif()
endfunction()

cork_source_state("${_topology_source}" "${_topology_before}" "${_topology_after}"
    0 "topology debug output" _topology_state)
cork_source_state("${_intersection_source}" "${_mesh_null_before}" "${_mesh_null_after}"
    0 "intersection null check" _mesh_null_state)
cork_source_state("${_intersection_source}" "${_mesh_size_before}" "${_mesh_size_after}"
    0 "intersection vertex count" _mesh_size_state)
cork_source_state("${_intersection_source}" "${_mesh_position_before}" "${_mesh_position_after}"
    1 "intersection vertex position" _mesh_position_state)
cork_source_state("${_intersection_source}" "${_vertex_iteration_before}" "${_vertex_iteration_after}"
    0 "intersection vertex iteration" _vertex_iteration_state)

if(_topology_state STREQUAL "patched" AND
   _mesh_null_state STREQUAL "patched" AND
   _mesh_size_state STREQUAL "patched" AND
   _mesh_position_state STREQUAL "patched" AND
   _vertex_iteration_state STREQUAL "patched")
    message(STATUS "Cork MSVC source fixes are present and verified")
    return()
endif()

if(DEFINED VERIFY_ONLY AND VERIFY_ONLY)
    message(FATAL_ERROR "Cork reused source is not fully patched for MSVC")
endif()

if(NOT _topology_state STREQUAL "original" OR
   NOT _mesh_null_state STREQUAL "original" OR
   NOT _mesh_size_state STREQUAL "original" OR
   NOT _mesh_position_state STREQUAL "original")
    message(FATAL_ERROR "Cork source is only partially patched for MSVC")
endif()

string(REPLACE "${_topology_before}" "${_topology_after}"
    _patched_topology_source "${_topology_source}")
string(REPLACE "${_mesh_null_before}" "${_mesh_null_after}"
    _patched_intersection_source "${_intersection_source}")
string(REPLACE "${_mesh_size_before}" "${_mesh_size_after}"
    _patched_intersection_source "${_patched_intersection_source}")
string(REPLACE "${_mesh_position_before}" "${_mesh_position_after}"
    _patched_intersection_source "${_patched_intersection_source}")
string(REPLACE "${_vertex_iteration_before}" "${_vertex_iteration_after}"
    _patched_intersection_source "${_patched_intersection_source}")

file(WRITE "${_topology_file}" "${_patched_topology_source}")
file(WRITE "${_intersection_file}" "${_patched_intersection_source}")

file(READ "${_topology_file}" _topology_source)
file(READ "${_intersection_file}" _intersection_source)
cork_source_state("${_topology_source}" "${_topology_before}" "${_topology_after}"
    0 "topology debug output" _topology_state)
cork_source_state("${_intersection_source}" "${_mesh_null_before}" "${_mesh_null_after}"
    0 "intersection null check" _mesh_null_state)
cork_source_state("${_intersection_source}" "${_mesh_size_before}" "${_mesh_size_after}"
    0 "intersection vertex count" _mesh_size_state)
cork_source_state("${_intersection_source}" "${_mesh_position_before}" "${_mesh_position_after}"
    1 "intersection vertex position" _mesh_position_state)
cork_source_state("${_intersection_source}" "${_vertex_iteration_before}" "${_vertex_iteration_after}"
    0 "intersection vertex iteration" _vertex_iteration_state)

if(NOT _topology_state STREQUAL "patched" OR
   NOT _mesh_null_state STREQUAL "patched" OR
   NOT _mesh_size_state STREQUAL "patched" OR
   NOT _mesh_position_state STREQUAL "patched" OR
   NOT _vertex_iteration_state STREQUAL "patched")
    message(FATAL_ERROR "Cork MSVC source fixes failed post-apply verification")
endif()

message(STATUS "Applied and verified Cork MSVC source fixes")
