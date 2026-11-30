//
// Created by qiayuan on 2022/7/26.
//

#pragma once

#include <ocs2_centroidal_model/AccessHelperFunctions.h>
#include <ocs2_core/misc/LoadData.h>
#include <ocs2_mpc/SystemObservation.h>
namespace legged
{
  using namespace ocs2;
  using namespace centroidal_model;
  class SafetyChecker
  {
  public:
    explicit SafetyChecker(const CentroidalModelInfo &info, std::string referenceFile) : info_(info)
    {
      loadData::loadStdVector(referenceFile, "minJointAngle", angle_min, false);
      loadData::loadStdVector(referenceFile, "maxJointAngle", angle_max, false);
      loadData::loadStdVector(referenceFile, "maxTorque", tau_max, false);
      loadData::loadStdVector(referenceFile, "maxJointVelocity", vel_max, false);
    }

    bool check(const SystemObservation &observation)
    {
      return checkOrientation(observation);
    }
    std::vector<double> angle_min;
    std::vector<double> angle_max;
    std::vector<double> vel_max;
    std::vector<double> tau_max;
    

  protected:
    bool checkOrientation(const SystemObservation &observation)
    {
      vector_t pose = getBasePose(observation.state, info_);
      if (pose(5) > M_PI / 3.0 || pose(5) < -M_PI / 3.0 ||
          pose(4) > M_PI / 2.0 || pose(4) < -M_PI / 2.0)
      {
        return false;
      }
      return true;
    }
    

    const CentroidalModelInfo &info_;
  };

} // namespace legged
