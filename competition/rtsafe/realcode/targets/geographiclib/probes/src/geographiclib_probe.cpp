// Census probe for GeographicLib: the navigation part of a vehicle's 100 Hz loop, in one of several modes. The vehicle
// moves on a slow loop around a start point.
//   geographiclib_probe <loop name> <cycles>

#include <cmath>
#include <vector>

#include <GeographicLib/AzimuthalEquidistant.hpp>
#include <GeographicLib/Geocentric.hpp>
#include <GeographicLib/Geodesic.hpp>
#include <GeographicLib/GeodesicExact.hpp>
#include <GeographicLib/GeodesicLine.hpp>
#include <GeographicLib/Gnomonic.hpp>
#include <GeographicLib/LambertConformalConic.hpp>
#include <GeographicLib/LocalCartesian.hpp>
#include <GeographicLib/NormalGravity.hpp>
#include <GeographicLib/PolygonArea.hpp>
#include <GeographicLib/Rhumb.hpp>
#include <GeographicLib/TransverseMercator.hpp>
#include <GeographicLib/UTMUPS.hpp>

#include "rtswe_eval/library_probe.hpp"

namespace
{

using namespace GeographicLib;
constexpr double kLat = 48.2;
constexpr double kLon = 11.6;

struct Fix {double lat, lon, h;};
Fix vehicle(int k) {return {kLat + 0.02 * std::sin(0.03 * k), kLon + 0.03 * std::cos(0.02 * k), 500.0 + 0.5 * k};}

const std::map<std::string, rtswe_eval::LibraryLoop> kLoops = {
  {"local_frame", {"position in a local frame and back, with the rotation", [] {
      return [frame = LocalCartesian(kLat, kLon, 480.0), rotation = std::vector<double>(9)](int k) mutable {
               const Fix f = vehicle(k);
               double x, y, z, lat, lon, h;
               frame.Forward(f.lat, f.lon, f.h, x, y, z, rotation);
               frame.Reverse(x + 1.0, y, z, lat, lon, h);
               double sum = 1e-3 * (x + y + z) + lat + lon + 1e-3 * h;
               for (const double r : rotation) {sum += r;}
               return sum;
             };
    }, 12603.4226295}},
  {"waypoint", {"distance and course to a waypoint, and the point ahead", [] {
      return [geodesic = Geodesic::WGS84()](int k) {
               const Fix f = vehicle(k);
               double s, azi1, azi2, lat, lon, m12, M12, M21, S12;
               geodesic.Inverse(f.lat, f.lon, 48.35, 11.8, s, azi1, azi2, m12, M12, M21, S12);
               geodesic.Direct(f.lat, f.lon, azi1, 0.5 * s, lat, lon);
               const GeodesicLine track = geodesic.InverseLine(kLat, kLon, f.lat, f.lon);
               double lat2, lon2;
               track.Position(2.0 * track.Distance(), lat2, lon2);
               return 1e-3 * s + azi1 + azi2 + lat + lon + M12 + 1e-9 * S12 + lat2 + lon2;
             };
    }, 67346.5815933}},
  {"waypoint_exact", {"distance and course to a waypoint with the exact method", [] {
      return [geodesic = GeodesicExact::WGS84()](int k) {
               const Fix f = vehicle(k);
               double s, azi1, azi2, lat, lon;
               geodesic.Inverse(f.lat, f.lon, 48.35, 11.8, s, azi1, azi2);
               geodesic.Direct(f.lat, f.lon, azi1, 0.5 * s, lat, lon);
               return 1e-3 * s + azi1 + azi2 + lat + lon;
             };
    }, 33495.767687}},
  {"grid", {"grid coordinates and back", [] {
      return [](int k) {
               const Fix f = vehicle(k);
               int zone;
               bool north;
               double x, y, gamma, scale, lat, lon;
               UTMUPS::Forward(f.lat, f.lon, zone, north, x, y, gamma, scale);
               UTMUPS::Reverse(zone, north, x + 10.0, y, lat, lon);
               double xt, yt;
               TransverseMercator::UTM().Forward(9.0, f.lat, f.lon, xt, yt);
               return 1e-5 * (x + y + xt + yt) + gamma + scale + lat + lon + zone;
             };
    }, 42084.2077855}},
  {"conic_map", {"position on a conic map and on two maps around the start", [] {
      return [conic = LambertConformalConic(Constants::WGS84_a(), Constants::WGS84_f(), 48.0, 49.0, 1.0),
                around = AzimuthalEquidistant(Geodesic::WGS84()), straight = Gnomonic(Geodesic::WGS84())](int k) {
               const Fix f = vehicle(k);
               double x, y, gamma, scale, lat, lon, xa, ya, xg, yg;
               conic.Forward(10.0, f.lat, f.lon, x, y, gamma, scale);
               conic.Reverse(10.0, x + 5.0, y, lat, lon);
               around.Forward(kLat, kLon, f.lat, f.lon, xa, ya);
               straight.Forward(kLat, kLon, f.lat, f.lon, xg, yg);
               return 1e-4 * (x + y + xa + ya + xg + yg) + gamma + scale + lat + lon;
             };
    }, 14108.1952927}},
  {"constant_course", {"distance on a constant course and the point ahead", [] {
      return [rhumb = Rhumb::WGS84()](int k) {
               const Fix f = vehicle(k);
               double s, azi, S12, lat, lon;
               rhumb.Inverse(f.lat, f.lon, 48.35, 11.8, s, azi, S12);
               rhumb.Direct(f.lat, f.lon, azi, 0.5 * s, lat, lon);
               return 1e-3 * s + azi + 1e-9 * S12 + lat + lon;
             };
    }, 46698.3412322}},
  {"gravity", {"the normal gravity at the vehicle", [] {
      return [](int k) {
               const Fix f = vehicle(k);
               double gy, gz, X, Y, Z, gx2, gy2, gz2;
               const NormalGravity & model = NormalGravity::WGS84();
               model.Gravity(f.lat, f.h, gy, gz);
               Geocentric::WGS84().Forward(f.lat, f.lon, f.h, X, Y, Z);
               return gz + 1e3 * gy + 1e-7 * model.U(X, Y, Z, gx2, gy2, gz2) + gx2 + gy2 + gz2;
             };
    }, -3715.44741459}},
  {"field_area", {"area and border of the field that the vehicle drives around", [] {
      return [area = PolygonArea(Geodesic::WGS84())](int k) mutable {
               const Fix f = vehicle(k);
               if (k % 50 == 0) {area.Clear();}
               area.AddPoint(f.lat, f.lon);
               double border, inside;
               area.TestPoint(kLat, kLon, false, true, border, inside);
               return 1e-3 * border + 1e-6 * inside;
             };
    }, 1293.20724265}},
};

}  // namespace

int main(int argc, char ** argv) {return rtswe_eval::run_library_probe(argc, argv, kLoops);}
