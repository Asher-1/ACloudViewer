Tutorial
========

Overview
--------

This tutorial provides step-by-step guides for using CloudViewer.

Tutorial Structure
------------------

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Category
     - Description
   * - :doc:`geometry/index`
     - Working with 3D geometries (Point clouds, Meshes, etc.)
   * - :doc:`visualization/index`
     - Interactive 3D visualization
   * - :doc:`pipelines/index`
     - Processing pipelines (registration, integration)
   * - :doc:`aicore`
     - AI model preparation, task inference, batch execution and visualization
   * - :doc:`reconstruction_system/index`
     - Complete pipeline to reconstruct a 3D scene from RGBD sequence
   * - :doc:`t_reconstruction_system/index`
     - Volumetric RGB-D reconstruction and dense RGB-D SLAM with tensor interface
   * - :doc:`sensor/index`
     - Sensor integration and data capture (Azure Kinect, RealSense)
   * - :doc:`advanced/index`
     - Advanced topics

.. toctree::
   :hidden:

   aicore

Getting Started
---------------

If you're new to CloudViewer, start here:

1. :doc:`../getting_started/installation` - Install CloudViewer
2. :doc:`../getting_started/quickstart` - Quick start guide
3. :doc:`geometry/pointcloud` - Your first point cloud
4. :doc:`visualization/visualization` - Basic visualization

Complete Examples
-----------------

All tutorials include complete, runnable code examples.

**Python Example:**

.. code-block:: python

   import cloudViewer as cv3d
   
   # Load and process
   pcd = cv3d.io.read_point_cloud("bunny.pcd")
   pcd_down = pcd.voxel_down_sample(0.05)
   
   # Visualize
   cv3d.visualization.draw([pcd_down], raw_mode=True)

**C++ Example:**

.. code-block:: cpp

   #include <cloudViewer/CloudViewer.h>
   
   int main() {
       auto pcd = cv::io::ReadPointCloud("bunny.pcd");
       auto pcd_down = pcd->VoxelDownSample(0.05);
       cv::visualization::DrawGeometries({pcd_down});
       return 0;
   }

.. seealso::

   - :doc:`../cpp_api` - C++ API Reference
   - :doc:`../getting_started/introduction` - Introduction

