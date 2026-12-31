#ifndef TASK_GENERATOR_GUI__MAP_DISPLAY_HPP_
#define TASK_GENERATOR_GUI__MAP_DISPLAY_HPP_

#include <map>
#include <QColor>
#include <QString>

#include <rviz_common/properties/color_property.hpp>
#include <rviz_default_plugins/displays/map/map_display.hpp>

namespace task_generator_gui
{

/// The Map display of rviz with the color schemes arena_map and arena_costmap, drawn in its color properties.
class MapDisplay : public rviz_default_plugins::displays::MapDisplay
{
  Q_OBJECT

public:
  MapDisplay();
  void onInitialize() override;

private Q_SLOTS:
  void updateArenaPalettes();

private:
  void addColor(const QString & name, const QColor & color, const QString & description);

  std::map<QString, rviz_common::properties::ColorProperty *> colors_;
};

}  // namespace task_generator_gui

#endif  // TASK_GENERATOR_GUI__MAP_DISPLAY_HPP_
