//
// Created by qiayuan on 2022/7/16.
//

#pragma once

#include <ocs2_centroidal_model/CentroidalModelInfo.h>
#include <ocs2_legged_robot/common/ModelSettings.h>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>
#include <memory>
#include <string>

namespace legged {
using namespace ocs2;
using namespace legged_robot;

class LeggedInterface {
 public:
  LeggedInterface(const std::string& taskFile, const std::string& urdfFile, const std::string& referenceFile);
  const ModelSettings& modelSettings() const { return modelSettings_; }
  PinocchioInterface& getPinocchioInterface() { return *pinocchioInterfacePtr_; }
  const CentroidalModelInfo& getCentroidalModelInfo() const { return centroidalModelInfo_; }

 private:
  void setupModel(const std::string& taskFile, const std::string& urdfFile, const std::string& referenceFile, bool verbose);
  ModelSettings modelSettings_;
  std::unique_ptr<PinocchioInterface> pinocchioInterfacePtr_;
  CentroidalModelInfo centroidalModelInfo_;
};
}  // namespace legged
