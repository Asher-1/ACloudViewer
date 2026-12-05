// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QColor>
#include <QIcon>
#include <QPixmap>
#include <QPointF>

class QPainter;

// Port of upstream pointcloud/icons.py: 24-unit glyphs drawn at 3x and
// centered on their non-transparent bounds.
QPixmap pointCloudCenterPixmap(const QPixmap& pixmap);

// get_icon(name, color, accent). Returns a null icon for names that have
// neither a drawer nor a shipped SVG, so the caller can fall back to the
// generic icon set exactly as upstream `_icon` does.
QIcon pointCloudIcon(const QString& name,
                     const QColor& color,
                     const QColor& accent);

// new_icon(name, "svg") followed by center_pixmap: a currentColor SVG from the
// plugin images, rasterized in the requested color. Null when not shipped.
QIcon pointCloudSvgIcon(const QString& name, const QColor& color);
