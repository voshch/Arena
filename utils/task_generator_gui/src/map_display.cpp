#include <task_generator_gui/map_display.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include <OgreDataStream.h>
#include <OgreTextureManager.h>

#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/properties/enum_property.hpp>
#include <rviz_common/properties/int_property.hpp>

namespace task_generator_gui
{

namespace
{

using Palette = std::vector<unsigned char>;

constexpr int kSchemes = 3;
constexpr int kFull = 100;
constexpr int kUnknown = 255;
constexpr double kFaintest = 0.3;
constexpr double kDensest = 0.9;
constexpr double kUnknownCost = 0.35;

void set(Palette & palette, int value, const QColor & color, double alpha = 1.0)
{
  const std::array<int, 4> rgba{
    color.red(), color.green(), color.blue(), static_cast<int>(std::lround(255 * alpha))};
  std::copy(rgba.begin(), rgba.end(), palette.begin() + 4 * value);
}

QColor mix(const QColor & from, const QColor & to, double share)
{
  const auto channel = [share](int a, int b) {
      return static_cast<int>(std::lround(a + (b - a) * share));
    };
  return QColor(
    channel(from.red(), to.red()), channel(from.green(), to.green()),
    channel(from.blue(), to.blue()));
}

Palette illegal()
{
  Palette palette(256 * 4, 0);
  for (int value = kFull + 1; value < kUnknown; ++value) {
    set(palette, value, QColor(0, 255, 0));
  }
  return palette;
}

Palette mapPalette(const QColor & free, const QColor & occupied, const QColor & unknown)
{
  Palette palette = illegal();
  for (int value = 0; value <= kFull; ++value) {
    set(palette, value, mix(free, occupied, value / static_cast<double>(kFull)));
  }
  set(palette, kUnknown, unknown);
  return palette;
}

Palette costmapPalette(
  const QColor & cost, const QColor & inscribed, const QColor & lethal, const QColor & unknown)
{
  Palette palette = illegal();
  for (int value = 1; value < kFull - 1; ++value) {
    const double share = std::pow(value / static_cast<double>(kFull), 0.8);
    set(palette, value, cost, kFaintest + (kDensest - kFaintest) * share);
  }
  set(palette, kFull - 1, inscribed);
  set(palette, kFull, lethal);
  set(palette, kUnknown, unknown, kUnknownCost);
  return palette;
}

Palette binary(const Palette & palette, int threshold)
{
  Palette out = palette;
  for (int value = 0; value <= kFull; ++value) {
    const int source = value < threshold ? 0 : kFull;
    std::copy_n(palette.begin() + 4 * source, 4, out.begin() + 4 * value);
  }
  return out;
}

Ogre::TexturePtr texture(Palette palette)
{
  static int count = 0;
  Ogre::DataStreamPtr stream(new Ogre::MemoryDataStream(palette.data(), palette.size()));
  return Ogre::TextureManager::getSingleton().loadRawData(
    "ArenaPaletteTexture" + std::to_string(count++), "rviz_rendering", stream, 256, 1,
    Ogre::PF_BYTE_RGBA, Ogre::TEX_TYPE_1D, 0);
}

}  // namespace

MapDisplay::MapDisplay()
{
  color_scheme_property_->addOption("arena_map", kSchemes);
  color_scheme_property_->addOption("arena_costmap", kSchemes + 1);
  addColor("Free Color", QColor(42, 44, 50), "Free cells in arena_map.");
  addColor("Occupied Color", QColor(150, 156, 172), "Occupied cells in arena_map.");
  addColor("Unknown Color", QColor(28, 29, 33), "Unknown cells in both schemes.");
  addColor("Cost Color", QColor(190, 0, 8), "Cost in arena_costmap, denser the higher it is.");
  addColor("Inscribed Color", QColor(255, 96, 44), "Cost 99 in arena_costmap.");
  addColor("Lethal Color", QColor(255, 222, 160), "Cost 100 in arena_costmap.");
  connect(
    binary_threshold_property_, &rviz_common::properties::Property::changed,
    this, &MapDisplay::updateArenaPalettes);
}

void MapDisplay::addColor(const QString & name, const QColor & color, const QString & description)
{
  colors_[name] = new rviz_common::properties::ColorProperty(
    name, color, description, this, SLOT(updateArenaPalettes()), this);
}

void MapDisplay::onInitialize()
{
  rviz_default_plugins::displays::MapDisplay::onInitialize();
  palette_textures_.resize(kSchemes + 2);
  palette_textures_binary_.resize(kSchemes + 2);
  color_scheme_transparency_.resize(kSchemes + 2, true);
  updateArenaPalettes();
}

void MapDisplay::updateArenaPalettes()
{
  if (palette_textures_.empty()) {
    return;
  }
  const auto color = [this](const QString & name) {return colors_.at(name)->getColor();};
  const std::array<Palette, 2> palettes{
    mapPalette(color("Free Color"), color("Occupied Color"), color("Unknown Color")),
    costmapPalette(
      color("Cost Color"), color("Inscribed Color"), color("Lethal Color"),
      color("Unknown Color"))};
  const int threshold = binary_threshold_property_->getInt();
  for (size_t i = 0; i < palettes.size(); ++i) {
    palette_textures_[kSchemes + i] = texture(palettes[i]);
    palette_textures_binary_[kSchemes + i] = texture(binary(palettes[i], threshold));
  }
  updatePalette();
}

}  // namespace task_generator_gui

PLUGINLIB_EXPORT_CLASS(task_generator_gui::MapDisplay, rviz_common::Display)
