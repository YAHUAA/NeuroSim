/*******************************************************************************
* Copyright (c) 2015-2017
* School of Electrical, Computer and Energy Engineering, Arizona State University
* PI: Prof. Shimeng Yu
* All rights reserved.
* 
* This source code is part of NeuroSim - a device-circuit-algorithm framework to benchmark 
* neuro-inspired architectures with synaptic devices(e.g., SRAM and emerging non-volatile memory). 
* Copyright of the model is maintained by the developers, and the model is distributed under 
* the terms of the Creative Commons Attribution-NonCommercial 4.0 International Public License 
* http://creativecommons.org/licenses/by-nc/4.0/legalcode.
* The source code is free and you can redistribute and/or modify it
* by providing that the following conditions are met:
* 
*  1) Redistributions of source code must retain the above copyright notice,
*     this list of conditions and the following disclaimer.
* 
*  2) Redistributions in binary form must reproduce the above copyright notice,
*     this list of conditions and the following disclaimer in the documentation
*     and/or other materials provided with the distribution.
* 
* THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
* ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
* WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
* DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
* FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
* DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
* SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
* CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
* OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
* OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
* 
* Developer list: 
*   Pai-Yu Chen     Email: pchen72 at asu dot edu 
*                    
*   Xiaochen Peng   Email: xpeng15 at asu dot edu
********************************************************************************/

#include <cstdio>
#include <random>
#include <cmath>
#include <iostream>
#include <fstream>
#include <string>
#include <stdlib.h>
#include <vector>
#include <sstream>
#include <chrono>
#include <algorithm>
#include "constant.h"
#include "formula.h"
#include "Param.h"
#include "Tile.h"
#include "Chip.h"
#include "ProcessingUnit.h"
#include "SubArray.h"
#include "Definition.h"

using namespace std;

vector<vector<double> > getNetStructure(const string &inputfile);

static int g_defaultMemcellType = -1;

struct BitSplit {
    int analogBits;
    int digitalBits;
};

struct LayerBreakdown {
    double readLatency = 0;
    double readDynamicEnergy = 0;
    double leakagePower = 0;
    double leakageEnergy = 0;
    double bufferLatency = 0;
    double bufferEnergy = 0;
    double icLatency = 0;
    double icEnergy = 0;
    double coreLatencyADC = 0;
    double coreLatencyAccum = 0;
    double coreLatencyOther = 0;
    double coreEnergyADC = 0;
    double coreEnergyAccum = 0;
    double coreEnergyOther = 0;
};

struct PPASummary {
    double chipArea = 0;
    double chipAreaArray = 0;
    double chipAreaIC = 0;
    double chipAreaADC = 0;
    double chipAreaAccum = 0;
    double chipAreaOther = 0;

    double clkPeriod = 0;

    double chipReadLatency = 0;
    double chipReadDynamicEnergy = 0;
    double chipLeakageEnergy = 0;
    double chipLeakagePower = 0;
    double chipBufferLatency = 0;
    double chipBufferEnergy = 0;
    double chipIcLatency = 0;
    double chipIcEnergy = 0;

    double chipLatencyADC = 0;
    double chipLatencyAccum = 0;
    double chipLatencyOther = 0;
    double chipEnergyADC = 0;
    double chipEnergyAccum = 0;
    double chipEnergyOther = 0;

    vector<LayerBreakdown> layers;
};

static BitSplit GetBitSplitForLayer(int layer) {
    BitSplit split{0, 0};
    int synapseBit = param->synapseBit;
    if (synapseBit <= 0) {
        return split;
    }
    int threshold = -1;
    if (layer >= 0 && layer < (int)param->bitSliceThresholdPerLayer.size()) {
        threshold = param->bitSliceThresholdPerLayer[layer];
    }
    if (threshold < 0) {
        int defaultType = (g_defaultMemcellType >= 0) ? g_defaultMemcellType : param->memcelltype;
        if (defaultType == 1) {
            split.digitalBits = synapseBit;
        } else {
            split.analogBits = synapseBit;
        }
        return split;
    }
    int analogBits = threshold + 1;
    if (analogBits < 0) {
        analogBits = 0;
    }
    if (analogBits > synapseBit) {
        analogBits = synapseBit;
    }
    split.analogBits = analogBits;
    split.digitalBits = synapseBit - analogBits;
    return split;
}

static vector<vector<double> > BuildScaledNetStructure(const vector<vector<double> > &netStructure, bool digital) {
    vector<vector<double> > scaled = netStructure;
    int synapseBit = param->synapseBit;
    for (int i = 0; i < (int)netStructure.size(); i++) {
        BitSplit split = GetBitSplitForLayer(i);
        int bits = digital ? split.digitalBits : split.analogBits;
        double ratio = (synapseBit > 0) ? ((double)bits / (double)synapseBit) : 0;
        if (scaled[i].size() > 5) {
            scaled[i][5] = scaled[i][5] * ratio;
        }
    }
    return scaled;
}

static bool HasActiveBits(const vector<vector<double> > &netStructure, bool digital) {
    for (int i = 0; i < (int)netStructure.size(); i++) {
        BitSplit split = GetBitSplitForLayer(i);
        if (digital && split.digitalBits > 0) {
            return true;
        }
        if (!digital && split.analogBits > 0) {
            return true;
        }
    }
    return false;
}

static void ApplyArrayType(bool digital) {
    if (digital) {
        param->memcelltype = param->digitalMemcellType;
        param->numRowSubArray = param->digitalNumRowSubArray;
        param->numColSubArray = param->digitalNumColSubArray;
    } else {
        param->memcelltype = param->analogMemcellType;
        param->numRowSubArray = param->analogNumRowSubArray;
        param->numColSubArray = param->analogNumColSubArray;
    }
    if ((param->conventionalSequential == 1 || param->conventionalSequential == 3 || param->conventionalSequential == 5)
        && (param->memcelltype == 1)) {
        param->numColMuxed = param->numColPerSynapse;
    }
}

static bool HasActiveLayers(const vector<vector<double> > &netStructure) {
    for (int i = 0; i < (int)netStructure.size(); i++) {
        if (netStructure[i].size() <= 5 || netStructure[i][5] <= 0) {
            continue;
        }
        if (param->bitPlaneMappingMode) {
            BitSplit split = GetBitSplitForLayer(i);
            int planeCount = split.analogBits + split.digitalBits;
            if (param->activePlaneType == 1) {
                planeCount = split.analogBits;
            } else if (param->activePlaneType == 2) {
                planeCount = split.digitalBits;
            }
            if (planeCount > 0) {
                return true;
            }
        } else {
            return true;
        }
    }
    return false;
}

static PPASummary RunPPAPass(const vector<vector<double> > &netStructure, const vector<string> &weightFiles, const vector<string> &inputFiles, const string &label, bool printDetail) {
    PPASummary summary;
    if (!HasActiveLayers(netStructure)) {
        return summary;
    }

    vector<int> markNM;
    vector<int> pipelineSpeedUp;
    double maxPESizeNM = 0;
    double maxTileSizeCM = 0;
    double numPENM = 0;
    markNM = ChipDesignInitialize(inputParameter, tech, cell, false, netStructure, &maxPESizeNM, &maxTileSizeCM, &numPENM);
    pipelineSpeedUp = ChipDesignInitialize(inputParameter, tech, cell, true, netStructure, &maxPESizeNM, &maxTileSizeCM, &numPENM);

    double desiredNumTileNM = 0;
    double desiredPESizeNM = 0;
    double desiredNumTileCM = 0;
    double desiredTileSizeCM = 0;
    double desiredPESizeCM = 0;
    int numTileRow = 0;
    int numTileCol = 0;

    vector<vector<double> > numTileEachLayer;
    vector<vector<double> > utilizationEachLayer;
    vector<vector<double> > speedUpEachLayer;
    vector<vector<double> > tileLocaEachLayer;

    numTileEachLayer = ChipFloorPlan(true, false, false, netStructure, markNM,
                    maxPESizeNM, maxTileSizeCM, numPENM, pipelineSpeedUp,
                    &desiredNumTileNM, &desiredPESizeNM, &desiredNumTileCM, &desiredTileSizeCM, &desiredPESizeCM, &numTileRow, &numTileCol);

    utilizationEachLayer = ChipFloorPlan(false, true, false, netStructure, markNM,
                    maxPESizeNM, maxTileSizeCM, numPENM, pipelineSpeedUp,
                    &desiredNumTileNM, &desiredPESizeNM, &desiredNumTileCM, &desiredTileSizeCM, &desiredPESizeCM, &numTileRow, &numTileCol);

    speedUpEachLayer = ChipFloorPlan(false, false, true, netStructure, markNM,
                    maxPESizeNM, maxTileSizeCM, numPENM, pipelineSpeedUp,
                    &desiredNumTileNM, &desiredPESizeNM, &desiredNumTileCM, &desiredTileSizeCM, &desiredPESizeCM, &numTileRow, &numTileCol);

    tileLocaEachLayer = ChipFloorPlan(false, false, false, netStructure, markNM,
                    maxPESizeNM, maxTileSizeCM, numPENM, pipelineSpeedUp,
                    &desiredNumTileNM, &desiredPESizeNM, &desiredNumTileCM, &desiredTileSizeCM, &desiredPESizeCM, &numTileRow, &numTileCol);

    if (printDetail) {
        cout << "------------------------------ FloorPlan (" << label << ") --------------------------------" <<  endl;
        cout << endl;
        cout << "Tile and PE size are optimized to maximize memory utilization ( = memory mapped by synapse / total memory on chip)" << endl;
        cout << endl;
        if (!param->novelMapping) {
            cout << "Desired Conventional Mapped Tile Storage Size: " << desiredTileSizeCM << "x" << desiredTileSizeCM << endl;
            cout << "Desired Conventional PE Storage Size: " << desiredPESizeCM << "x" << desiredPESizeCM << endl;
        } else {
            cout << "Desired Conventional Mapped Tile Storage Size: " << desiredTileSizeCM << "x" << desiredTileSizeCM << endl;
            cout << "Desired Conventional PE Storage Size: " << desiredPESizeCM << "x" << desiredPESizeCM << endl;
            cout << "Desired Novel Mapped Tile Storage Size: " << numPENM << "x" << desiredPESizeNM << "x" << desiredPESizeNM << endl;
        }
        cout << "User-defined SubArray Size: " << param->numRowSubArray << "x" << param->numColSubArray << endl;
        cout << endl;
        cout << "----------------- # of tile used for each layer -----------------" <<  endl;
        double totalNumTile = 0;
        for (int i=0; i<netStructure.size(); i++) {
            cout << "layer" << i+1 << ": " << numTileEachLayer[0][i] * numTileEachLayer[1][i] << endl;
            totalNumTile += numTileEachLayer[0][i] * numTileEachLayer[1][i];
        }
        cout << endl;

        cout << "----------------- Speed-up of each layer ------------------" <<  endl;
        for (int i=0; i<netStructure.size(); i++) {
            cout << "layer" << i+1 << ": " << speedUpEachLayer[0][i] * speedUpEachLayer[1][i] << endl;
        }
        cout << endl;

        cout << "----------------- Utilization of each layer ------------------" <<  endl;
        double realMappedMemory = 0;
        for (int i=0; i<netStructure.size(); i++) {
            cout << "layer" << i+1 << ": " << utilizationEachLayer[i][0] << endl;
            realMappedMemory += numTileEachLayer[0][i] * numTileEachLayer[1][i] * utilizationEachLayer[i][0];
        }
        if (totalNumTile > 0) {
            cout << "Memory Utilization of Whole Chip: " << realMappedMemory/totalNumTile*100 << " % " << endl;
        }
        cout << endl;
        cout << "---------------------------- FloorPlan Done ------------------------------" <<  endl;
        cout << endl;
        cout << endl;
        cout << endl;
    }

    ChipInitialize(inputParameter, tech, cell, netStructure, markNM, numTileEachLayer,
                    numPENM, desiredNumTileNM, desiredPESizeNM, desiredNumTileCM, desiredTileSizeCM, desiredPESizeCM, numTileRow, numTileCol);

    double chipHeight = 0;
    double chipWidth = 0;
    double CMTileheight = 0;
    double CMTilewidth = 0;
    double NMTileheight = 0;
    double NMTilewidth = 0;
    vector<double> chipAreaResults;
    chipAreaResults = ChipCalculateArea(inputParameter, tech, cell, desiredNumTileNM, numPENM, desiredPESizeNM, desiredNumTileCM, desiredTileSizeCM, desiredPESizeCM, numTileRow,
                    &chipHeight, &chipWidth, &CMTileheight, &CMTilewidth, &NMTileheight, &NMTilewidth);

    summary.chipArea = chipAreaResults[0];
    summary.chipAreaIC = chipAreaResults[1];
    summary.chipAreaADC = chipAreaResults[2];
    summary.chipAreaAccum = chipAreaResults[3];
    summary.chipAreaOther = chipAreaResults[4];
    summary.chipAreaArray = chipAreaResults[5];

    double clkPeriod = 0;
    double layerclkPeriod = 0;

    double chipReadLatency = 0;
    double chipReadDynamicEnergy = 0;
    double chipLeakageEnergy = 0;
    double chipLeakage = 0;
    double chipbufferLatency = 0;
    double chipbufferReadDynamicEnergy = 0;
    double chipicLatency = 0;
    double chipicReadDynamicEnergy = 0;

    double chipLatencyADC = 0;
    double chipLatencyAccum = 0;
    double chipLatencyOther = 0;
    double chipEnergyADC = 0;
    double chipEnergyAccum = 0;
    double chipEnergyOther = 0;

    double layerReadLatency = 0;
    double layerReadDynamicEnergy = 0;
    double tileLeakage = 0;
    double tileLeakageSRAMInUse = 0;
    double layerbufferLatency = 0;
    double layerbufferDynamicEnergy = 0;
    double layericLatency = 0;
    double layericDynamicEnergy = 0;

    double coreLatencyADC = 0;
    double coreLatencyAccum = 0;
    double coreLatencyOther = 0;
    double coreEnergyADC = 0;
    double coreEnergyAccum = 0;
    double coreEnergyOther = 0;

    summary.layers.clear();
    summary.layers.resize(netStructure.size());

    if (param->synchronous){
        for (int i=0; i<netStructure.size(); i++) {
            ChipCalculatePerformance(inputParameter, tech, cell, i, weightFiles[i], weightFiles[i], inputFiles[i], netStructure[i][6],
                        netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                        numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                        &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                        &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, true, &layerclkPeriod);
            if(clkPeriod < layerclkPeriod){
                clkPeriod = layerclkPeriod;
            }
        }
        summary.clkPeriod = clkPeriod;
        if(param->clkFreq > 1/clkPeriod){
            param->clkFreq = 1/clkPeriod;
        }
    }

    if (! param->pipeline) {
        for (int i=0; i<netStructure.size(); i++) {
            LayerBreakdown breakdown;
            ChipCalculatePerformance(inputParameter, tech, cell, i, weightFiles[i], weightFiles[i], inputFiles[i], netStructure[i][6],
                        netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                        numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                        &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                        &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, false, &layerclkPeriod);
            if (param->synchronous) {
                layerReadLatency *= clkPeriod;
                layerbufferLatency *= clkPeriod;
                layericLatency *= clkPeriod;
                coreLatencyADC *= clkPeriod;
                coreLatencyAccum *= clkPeriod;
                coreLatencyOther *= clkPeriod;
            }

            double numTileOtherLayer = 0;
            double layerLeakageEnergy = 0;
            for (int j=0; j<netStructure.size(); j++) {
                if (j != i) {
                    numTileOtherLayer += numTileEachLayer[0][j] * numTileEachLayer[1][j];
                }
            }
            layerLeakageEnergy = (numTileOtherLayer * tileLeakage + numTileEachLayer[0][i] * numTileEachLayer[1][i] * tileLeakageSRAMInUse) * layerReadLatency;

            breakdown.readLatency = layerReadLatency;
            breakdown.readDynamicEnergy = layerReadDynamicEnergy;
            breakdown.leakagePower = numTileEachLayer[0][i] * numTileEachLayer[1][i] * tileLeakage;
            breakdown.leakageEnergy = layerLeakageEnergy;
            breakdown.bufferLatency = layerbufferLatency;
            breakdown.bufferEnergy = layerbufferDynamicEnergy;
            breakdown.icLatency = layericLatency;
            breakdown.icEnergy = layericDynamicEnergy;
            breakdown.coreLatencyADC = coreLatencyADC;
            breakdown.coreLatencyAccum = coreLatencyAccum;
            breakdown.coreLatencyOther = coreLatencyOther;
            breakdown.coreEnergyADC = coreEnergyADC;
            breakdown.coreEnergyAccum = coreEnergyAccum;
            breakdown.coreEnergyOther = coreEnergyOther;
            summary.layers[i] = breakdown;

            chipReadLatency += layerReadLatency;
            chipReadDynamicEnergy += layerReadDynamicEnergy;
            chipLeakageEnergy += layerLeakageEnergy;
            chipLeakage += tileLeakage*numTileEachLayer[0][i] * numTileEachLayer[1][i];
            chipbufferLatency += layerbufferLatency;
            chipbufferReadDynamicEnergy += layerbufferDynamicEnergy;
            chipicLatency += layericLatency;
            chipicReadDynamicEnergy += layericDynamicEnergy;

            chipLatencyADC += coreLatencyADC;
            chipLatencyAccum += coreLatencyAccum;
            chipLatencyOther += coreLatencyOther;
            chipEnergyADC += coreEnergyADC;
            chipEnergyAccum += coreEnergyAccum;
            chipEnergyOther += coreEnergyOther;
        }
    } else {
        double systemClock = 0;
        vector<double> readLatencyPerLayer;
        vector<double> readDynamicEnergyPerLayer;
        vector<double> leakagePowerPerLayer;
        vector<double> bufferLatencyPerLayer;
        vector<double> bufferEnergyPerLayer;
        vector<double> icLatencyPerLayer;
        vector<double> icEnergyPerLayer;

        vector<double> coreLatencyADCPerLayer;
        vector<double> coreEnergyADCPerLayer;
        vector<double> coreLatencyAccumPerLayer;
        vector<double> coreEnergyAccumPerLayer;
        vector<double> coreLatencyOtherPerLayer;
        vector<double> coreEnergyOtherPerLayer;

        for (int i=0; i<netStructure.size(); i++) {
            ChipCalculatePerformance(inputParameter, tech, cell, i, weightFiles[i], weightFiles[i], inputFiles[i], netStructure[i][6],
                        netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                        numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                        &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                        &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, false, &layerclkPeriod);
            if (param->synchronous) {
                layerReadLatency *= clkPeriod;
                layerbufferLatency *= clkPeriod;
                layericLatency *= clkPeriod;
                coreLatencyADC *= clkPeriod;
                coreLatencyAccum *= clkPeriod;
                coreLatencyOther *= clkPeriod;
            }

            systemClock = MAX(systemClock, layerReadLatency);

            readLatencyPerLayer.push_back(layerReadLatency);
            readDynamicEnergyPerLayer.push_back(layerReadDynamicEnergy);
            leakagePowerPerLayer.push_back(numTileEachLayer[0][i] * numTileEachLayer[1][i] * (tileLeakage * (systemClock-readLatencyPerLayer[i]) + tileLeakageSRAMInUse * readLatencyPerLayer[i]) / systemClock);
            bufferLatencyPerLayer.push_back(layerbufferLatency);
            bufferEnergyPerLayer.push_back(layerbufferDynamicEnergy);
            icLatencyPerLayer.push_back(layericLatency);
            icEnergyPerLayer.push_back(layericDynamicEnergy);

            coreLatencyADCPerLayer.push_back(coreLatencyADC);
            coreEnergyADCPerLayer.push_back(coreEnergyADC);
            coreLatencyAccumPerLayer.push_back(coreLatencyAccum);
            coreEnergyAccumPerLayer.push_back(coreEnergyAccum);
            coreLatencyOtherPerLayer.push_back(coreLatencyOther);
            coreEnergyOtherPerLayer.push_back(coreEnergyOther);
        }

        for (int i=0; i<netStructure.size(); i++) {
            LayerBreakdown breakdown;
            breakdown.readLatency = readLatencyPerLayer[i];
            breakdown.readDynamicEnergy = readDynamicEnergyPerLayer[i];
            breakdown.leakagePower = leakagePowerPerLayer[i];
            breakdown.leakageEnergy = leakagePowerPerLayer[i] * systemClock;
            breakdown.bufferLatency = bufferLatencyPerLayer[i];
            breakdown.bufferEnergy = bufferEnergyPerLayer[i];
            breakdown.icLatency = icLatencyPerLayer[i];
            breakdown.icEnergy = icEnergyPerLayer[i];
            breakdown.coreLatencyADC = coreLatencyADCPerLayer[i];
            breakdown.coreLatencyAccum = coreLatencyAccumPerLayer[i];
            breakdown.coreLatencyOther = coreLatencyOtherPerLayer[i];
            breakdown.coreEnergyADC = coreEnergyADCPerLayer[i];
            breakdown.coreEnergyAccum = coreEnergyAccumPerLayer[i];
            breakdown.coreEnergyOther = coreEnergyOtherPerLayer[i];
            summary.layers[i] = breakdown;

            chipReadLatency = systemClock;
            chipReadDynamicEnergy += readDynamicEnergyPerLayer[i];
            chipLeakageEnergy += leakagePowerPerLayer[i] * systemClock;
            chipLeakage += leakagePowerPerLayer[i];
            chipbufferLatency = MAX(chipbufferLatency, bufferLatencyPerLayer[i]);
            chipbufferReadDynamicEnergy += bufferEnergyPerLayer[i];
            chipicLatency = MAX(chipicLatency, icLatencyPerLayer[i]);
            chipicReadDynamicEnergy += icEnergyPerLayer[i];

            chipLatencyADC = MAX(chipLatencyADC, coreLatencyADCPerLayer[i]);
            chipLatencyAccum = MAX(chipLatencyAccum, coreLatencyAccumPerLayer[i]);
            chipLatencyOther = MAX(chipLatencyOther, coreLatencyOtherPerLayer[i]);
            chipEnergyADC += coreEnergyADCPerLayer[i];
            chipEnergyAccum += coreEnergyAccumPerLayer[i];
            chipEnergyOther += coreEnergyOtherPerLayer[i];
        }
    }

    summary.chipReadLatency = chipReadLatency;
    summary.chipReadDynamicEnergy = chipReadDynamicEnergy;
    summary.chipLeakageEnergy = chipLeakageEnergy;
    summary.chipLeakagePower = chipLeakage;
    summary.chipBufferLatency = chipbufferLatency;
    summary.chipBufferEnergy = chipbufferReadDynamicEnergy;
    summary.chipIcLatency = chipicLatency;
    summary.chipIcEnergy = chipicReadDynamicEnergy;
    summary.chipLatencyADC = chipLatencyADC;
    summary.chipLatencyAccum = chipLatencyAccum;
    summary.chipLatencyOther = chipLatencyOther;
    summary.chipEnergyADC = chipEnergyADC;
    summary.chipEnergyAccum = chipEnergyAccum;
    summary.chipEnergyOther = chipEnergyOther;

    if (printDetail) {
        cout << "------------------------------ Summary (" << label << ") --------------------------------" <<  endl;
        cout << endl;
        cout << "ChipArea : " << summary.chipArea*1e12 << "um^2" << endl;
        cout << "Chip total CIM array : " << summary.chipAreaArray*1e12 << "um^2" << endl;
        cout << "Total IC Area on chip (Global and Tile/PE local): " << summary.chipAreaIC*1e12 << "um^2" << endl;
        cout << "Total ADC (or S/As and precharger for SRAM) Area on chip : " << summary.chipAreaADC*1e12 << "um^2" << endl;
        cout << "Total Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) on chip : " << summary.chipAreaAccum*1e12 << "um^2" << endl;
        cout << "Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, pooling and activation units) : " << summary.chipAreaOther*1e12 << "um^2" << endl;
        cout << endl;
        if (! param->pipeline) {
            if (param->synchronous) cout << "Chip clock period is: " << summary.clkPeriod*1e9 << "ns" <<endl;
            cout << "Chip layer-by-layer readLatency (per image) is: " << summary.chipReadLatency*1e9 << "ns" << endl;
            cout << "Chip total readDynamicEnergy is: " << summary.chipReadDynamicEnergy*1e12 << "pJ" << endl;
            cout << "Chip total leakage Energy is: " << summary.chipLeakageEnergy*1e12 << "pJ" << endl;
            cout << "Chip total leakage Power is: " << summary.chipLeakagePower*1e6 << "uW" << endl;
            cout << "Chip buffer readLatency is: " << summary.chipBufferLatency*1e9 << "ns" << endl;
            cout << "Chip buffer readDynamicEnergy is: " << summary.chipBufferEnergy*1e12 << "pJ" << endl;
            cout << "Chip ic readLatency is: " << summary.chipIcLatency*1e9 << "ns" << endl;
            cout << "Chip ic readDynamicEnergy is: " << summary.chipIcEnergy*1e12 << "pJ" << endl;
        } else {
            if (param->synchronous) cout << "Chip clock period is: " << summary.clkPeriod*1e9 << "ns" <<endl;
            cout << "Chip pipeline-system-clock-cycle (per image) is: " << summary.chipReadLatency*1e9 << "ns" << endl;
            cout << "Chip pipeline-system readDynamicEnergy (per image) is: " << summary.chipReadDynamicEnergy*1e12 << "pJ" << endl;
            cout << "Chip pipeline-system leakage Energy (per image) is: " << summary.chipLeakageEnergy*1e12 << "pJ" << endl;
            cout << "Chip pipeline-system leakage Power (per image) is: " << summary.chipLeakagePower*1e6 << "uW" << endl;
            cout << "Chip pipeline-system buffer readLatency (per image) is: " << summary.chipBufferLatency*1e9 << "ns" << endl;
            cout << "Chip pipeline-system buffer readDynamicEnergy (per image) is: " << summary.chipBufferEnergy*1e12 << "pJ" << endl;
            cout << "Chip pipeline-system ic readLatency (per image) is: " << summary.chipIcLatency*1e9 << "ns" << endl;
            cout << "Chip pipeline-system ic readDynamicEnergy (per image) is: " << summary.chipIcEnergy*1e12 << "pJ" << endl;
        }
        cout << endl;
        cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
        cout << endl;
        cout << "----------- ADC (or S/As and precharger for SRAM) readLatency is : " << summary.chipLatencyADC*1e9 << "ns" << endl;
        cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readLatency is : " << summary.chipLatencyAccum*1e9 << "ns" << endl;
        cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readLatency is : " << summary.chipLatencyOther*1e9 << "ns" << endl;
        cout << "----------- ADC (or S/As and precharger for SRAM) readDynamicEnergy is : " << summary.chipEnergyADC*1e12 << "pJ" << endl;
        cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readDynamicEnergy is : " << summary.chipEnergyAccum*1e12 << "pJ" << endl;
        cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readDynamicEnergy is : " << summary.chipEnergyOther*1e12 << "pJ" << endl;
        cout << endl;
    }

    return summary;
}

static PPASummary CombineSummaries(const PPASummary &analog, const PPASummary &digital) {
    PPASummary combined;
    combined.chipArea = analog.chipArea + digital.chipArea;
    combined.chipAreaArray = analog.chipAreaArray + digital.chipAreaArray;
    combined.chipAreaIC = analog.chipAreaIC + digital.chipAreaIC;
    combined.chipAreaADC = analog.chipAreaADC + digital.chipAreaADC;
    combined.chipAreaAccum = analog.chipAreaAccum + digital.chipAreaAccum;
    combined.chipAreaOther = analog.chipAreaOther + digital.chipAreaOther;
    combined.clkPeriod = MAX(analog.clkPeriod, digital.clkPeriod);

    size_t layerCount = max(analog.layers.size(), digital.layers.size());
    combined.layers.clear();
    combined.layers.resize(layerCount);
    for (size_t i = 0; i < layerCount; i++) {
        LayerBreakdown a;
        LayerBreakdown d;
        if (i < analog.layers.size()) {
            a = analog.layers[i];
        }
        if (i < digital.layers.size()) {
            d = digital.layers[i];
        }
        LayerBreakdown c;
        c.readLatency = MAX(a.readLatency, d.readLatency);
        c.bufferLatency = MAX(a.bufferLatency, d.bufferLatency);
        c.icLatency = MAX(a.icLatency, d.icLatency);
        c.coreLatencyADC = MAX(a.coreLatencyADC, d.coreLatencyADC);
        c.coreLatencyAccum = MAX(a.coreLatencyAccum, d.coreLatencyAccum);
        c.coreLatencyOther = MAX(a.coreLatencyOther, d.coreLatencyOther);

        c.readDynamicEnergy = a.readDynamicEnergy + d.readDynamicEnergy;
        c.leakagePower = a.leakagePower + d.leakagePower;
        c.leakageEnergy = a.leakageEnergy + d.leakageEnergy;
        c.bufferEnergy = a.bufferEnergy + d.bufferEnergy;
        c.icEnergy = a.icEnergy + d.icEnergy;
        c.coreEnergyADC = a.coreEnergyADC + d.coreEnergyADC;
        c.coreEnergyAccum = a.coreEnergyAccum + d.coreEnergyAccum;
        c.coreEnergyOther = a.coreEnergyOther + d.coreEnergyOther;
        combined.layers[i] = c;
    }

    combined.chipReadDynamicEnergy = 0;
    combined.chipLeakageEnergy = 0;
    combined.chipLeakagePower = 0;
    combined.chipBufferEnergy = 0;
    combined.chipIcEnergy = 0;
    combined.chipEnergyADC = 0;
    combined.chipEnergyAccum = 0;
    combined.chipEnergyOther = 0;

    combined.chipReadLatency = 0;
    combined.chipBufferLatency = 0;
    combined.chipIcLatency = 0;
    combined.chipLatencyADC = 0;
    combined.chipLatencyAccum = 0;
    combined.chipLatencyOther = 0;

    for (size_t i = 0; i < layerCount; i++) {
        combined.chipReadDynamicEnergy += combined.layers[i].readDynamicEnergy;
        combined.chipLeakageEnergy += combined.layers[i].leakageEnergy;
        combined.chipLeakagePower += combined.layers[i].leakagePower;
        combined.chipBufferEnergy += combined.layers[i].bufferEnergy;
        combined.chipIcEnergy += combined.layers[i].icEnergy;
        combined.chipEnergyADC += combined.layers[i].coreEnergyADC;
        combined.chipEnergyAccum += combined.layers[i].coreEnergyAccum;
        combined.chipEnergyOther += combined.layers[i].coreEnergyOther;
    }

    if (!param->pipeline) {
        for (size_t i = 0; i < layerCount; i++) {
            combined.chipReadLatency += combined.layers[i].readLatency;
            combined.chipBufferLatency += combined.layers[i].bufferLatency;
            combined.chipIcLatency += combined.layers[i].icLatency;
            combined.chipLatencyADC += combined.layers[i].coreLatencyADC;
            combined.chipLatencyAccum += combined.layers[i].coreLatencyAccum;
            combined.chipLatencyOther += combined.layers[i].coreLatencyOther;
        }
    } else {
        for (size_t i = 0; i < layerCount; i++) {
            combined.chipReadLatency = MAX(combined.chipReadLatency, combined.layers[i].readLatency);
            combined.chipBufferLatency = MAX(combined.chipBufferLatency, combined.layers[i].bufferLatency);
            combined.chipIcLatency = MAX(combined.chipIcLatency, combined.layers[i].icLatency);
            combined.chipLatencyADC = MAX(combined.chipLatencyADC, combined.layers[i].coreLatencyADC);
            combined.chipLatencyAccum = MAX(combined.chipLatencyAccum, combined.layers[i].coreLatencyAccum);
            combined.chipLatencyOther = MAX(combined.chipLatencyOther, combined.layers[i].coreLatencyOther);
        }
    }

    return combined;
}

static void PrintPPASummary(const PPASummary &summary, const string &label) {
    cout << "------------------------------ Summary (" << label << ") --------------------------------" <<  endl;
    cout << endl;
    cout << "ChipArea : " << summary.chipArea*1e12 << "um^2" << endl;
    cout << "Chip total CIM array : " << summary.chipAreaArray*1e12 << "um^2" << endl;
    cout << "Total IC Area on chip (Global and Tile/PE local): " << summary.chipAreaIC*1e12 << "um^2" << endl;
    cout << "Total ADC (or S/As and precharger for SRAM) Area on chip : " << summary.chipAreaADC*1e12 << "um^2" << endl;
    cout << "Total Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) on chip : " << summary.chipAreaAccum*1e12 << "um^2" << endl;
    cout << "Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, pooling and activation units) : " << summary.chipAreaOther*1e12 << "um^2" << endl;
    cout << endl;
    if (! param->pipeline) {
        if (param->synchronous) cout << "Chip clock period is: " << summary.clkPeriod*1e9 << "ns" <<endl;
        cout << "Chip layer-by-layer readLatency (per image) is: " << summary.chipReadLatency*1e9 << "ns" << endl;
        cout << "Chip total readDynamicEnergy is: " << summary.chipReadDynamicEnergy*1e12 << "pJ" << endl;
        cout << "Chip total leakage Energy is: " << summary.chipLeakageEnergy*1e12 << "pJ" << endl;
        cout << "Chip total leakage Power is: " << summary.chipLeakagePower*1e6 << "uW" << endl;
        cout << "Chip buffer readLatency is: " << summary.chipBufferLatency*1e9 << "ns" << endl;
        cout << "Chip buffer readDynamicEnergy is: " << summary.chipBufferEnergy*1e12 << "pJ" << endl;
        cout << "Chip ic readLatency is: " << summary.chipIcLatency*1e9 << "ns" << endl;
        cout << "Chip ic readDynamicEnergy is: " << summary.chipIcEnergy*1e12 << "pJ" << endl;
    } else {
        if (param->synchronous) cout << "Chip clock period is: " << summary.clkPeriod*1e9 << "ns" <<endl;
        cout << "Chip pipeline-system-clock-cycle (per image) is: " << summary.chipReadLatency*1e9 << "ns" << endl;
        cout << "Chip pipeline-system readDynamicEnergy (per image) is: " << summary.chipReadDynamicEnergy*1e12 << "pJ" << endl;
        cout << "Chip pipeline-system leakage Energy (per image) is: " << summary.chipLeakageEnergy*1e12 << "pJ" << endl;
        cout << "Chip pipeline-system leakage Power (per image) is: " << summary.chipLeakagePower*1e6 << "uW" << endl;
        cout << "Chip pipeline-system buffer readLatency (per image) is: " << summary.chipBufferLatency*1e9 << "ns" << endl;
        cout << "Chip pipeline-system buffer readDynamicEnergy is: " << summary.chipBufferEnergy*1e12 << "pJ" << endl;
        cout << "Chip pipeline-system ic readLatency is: " << summary.chipIcLatency*1e9 << "ns" << endl;
        cout << "Chip pipeline-system ic readDynamicEnergy is: " << summary.chipIcEnergy*1e12 << "pJ" << endl;
    }
    cout << endl;
    cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
    cout << endl;
    cout << "----------- ADC (or S/As and precharger for SRAM) readLatency is : " << summary.chipLatencyADC*1e9 << "ns" << endl;
    cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readLatency is : " << summary.chipLatencyAccum*1e9 << "ns" << endl;
    cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readLatency is : " << summary.chipLatencyOther*1e9 << "ns" << endl;
    cout << "----------- ADC (or S/As and precharger for SRAM) readDynamicEnergy is : " << summary.chipEnergyADC*1e12 << "pJ" << endl;
    cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readDynamicEnergy is : " << summary.chipEnergyAccum*1e12 << "pJ" << endl;
    cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readDynamicEnergy is : " << summary.chipEnergyOther*1e12 << "pJ" << endl;
    cout << endl;
}

int main(int argc, char * argv[]) {   

    auto start = chrono::high_resolution_clock::now();
    
    gen.seed(0);
    
    vector<vector<double> > netStructure;
    netStructure = getNetStructure(argv[1]);
    
    // define weight/input/memory precision from wrapper
    param->synapseBit = atoi(argv[2]);              // precision of synapse weight
    param->numBitInput = atoi(argv[3]);             // precision of input neural activation
    int previousNumRowSubArray = param->numRowSubArray;
    int previousNumColSubArray = param->numColSubArray;
    param->numRowSubArray = atoi(argv[4]);             // number row of subarray
    param->numColSubArray = atoi(argv[4]);             // number column of subarray
    param->numRowParallel = atoi(argv[5]);             // number of enabled rows of subarray (partial parallel mode)
    if (param->analogNumRowSubArray == previousNumRowSubArray) {
        param->analogNumRowSubArray = param->numRowSubArray;
    }
    if (param->digitalNumRowSubArray == previousNumRowSubArray) {
        param->digitalNumRowSubArray = param->numRowSubArray;
    }
    if (param->analogNumColSubArray == previousNumColSubArray) {
        param->analogNumColSubArray = param->numColSubArray;
    }
    if (param->digitalNumColSubArray == previousNumColSubArray) {
        param->digitalNumColSubArray = param->numColSubArray;
    }

    param->bitSliceThresholdPerLayer.clear();
    param->bitSliceThresholdPerLayer.reserve(netStructure.size());
    for (size_t i = 0; i < netStructure.size(); i++) {
        int threshold = -1;
        if (netStructure[i].size() >= 9) {
            threshold = (int)lround(netStructure[i][8]);
        }
        param->bitSliceThresholdPerLayer.push_back(threshold);
    }

    vector<string> weightFiles;
    vector<string> inputFiles;
    weightFiles.reserve(netStructure.size());
    inputFiles.reserve(netStructure.size());
    for (size_t i = 0; i < netStructure.size(); i++) {
        int weightIndex = 2 * (int)i + 6;
        int inputIndex = weightIndex + 1;
        if (weightIndex < argc) {
            weightFiles.push_back(argv[weightIndex]);
        } else {
            weightFiles.push_back("");
        }
        if (inputIndex < argc) {
            inputFiles.push_back(argv[inputIndex]);
        } else {
            inputFiles.push_back("");
        }
    }

    g_defaultMemcellType = param->memcelltype;
    param->defaultMemcellType = param->memcelltype;


    if (param->cellBit > param->synapseBit) {
        cout << "ERROR!: Memory precision is even higher than synapse precision, please modify 'cellBit' in Param.cpp!" << endl;
        param->cellBit = param->synapseBit;
    }

    // 1.5 update: warning for the incompatible modes for a given device technology
    if ( param->memcelltype == 4 && param->technode !=22) {

        cout << "ERROR!: nvCap-CIM is only supported for 22 nm!" << endl;
        exit(-1);
    }
    

    if ( param->memcelltype == 2 && param->technode <=14) {

        cout << "ERROR!: RRAM-CIM is not supported beyond 22 nm!" << endl;
        exit(-1);
    }

    if ( param->deviceroadmap == 1 && param->technode <=14) {

        cout << "ERROR!: HP technology is not supported for 14 nm and beyond!" << endl;
        exit(-1);
    }

    if ( param->temp != 300 && param->technode <=14) {

        cout << "ERROR!: only 300K operation is supported for 14 nm and beyond!" << endl;
        exit(-1);
    }

    if ((param->sync_data_transfer)) {
    if (!((param->sync_data_transfer) && (param->globalBusType == true) && (param->chipActivation == true) 
    && (param->novelMapping == true) && (param->pipeline== true) 
    && (param->synchronous == true) && (param->globalBufferType == false)))

    {   cout << "ERROR!: sync_data_transfer mode not supported for the current parameter combimation!" << endl;
        exit(-1);
    }
    }

    if ((param->technode<=14) && (param->temp !=300))
    {
        cout << "WARNING!: TECHNOLOGY NODE UNDER 14NM IS ONLY SUPPORTED AT 300K TEMPERATURE!" << endl;
    }
    /*** initialize operationMode as default ***/
    param->conventionalParallel = 0;
    param->conventionalSequential = 0;
    param->BNNparallelMode = 0;                // parallel BNN
    param->BNNsequentialMode = 0;              // sequential BNN
    param->XNORsequentialMode = 0;           // Use several multi-bit RRAM as one synapse
    param->XNORparallelMode = 0;         // Use several multi-bit RRAM as one synapse
    switch(param->operationmode) {
        case 6:     param->XNORparallelMode = 1;               break;     
        case 5:     param->XNORsequentialMode = 1;             break;     
        case 4:     param->BNNparallelMode = 1;                break;     
        case 3:     param->BNNsequentialMode = 1;              break;    
        case 2:     param->conventionalParallel = 1;           break;     
        case 1:     param->conventionalSequential = 1;         break;    
        case -1:    break;
        default:    exit(-1);
    }
    
    if (param->XNORparallelMode || param->XNORsequentialMode) {
        param->numRowPerSynapse = 2;
    } else {
        param->numRowPerSynapse = 1;
    }
    if (param->BNNparallelMode) {
        param->numColPerSynapse = 2;
    } else if (param->XNORparallelMode || param->XNORsequentialMode || param->BNNsequentialMode) {
        param->numColPerSynapse = 1;
    } else {
        param->numColPerSynapse = ceil((double)param->synapseBit/(double)param->cellBit); 
    }
    

    // 1.4 update : Implementation for conventional sequential 
    if ( ( param->conventionalSequential == 1 || param->conventionalSequential == 3 || param->conventionalSequential == 5 ) && (param->memcelltype==1) )
    {
    param->numColMuxed = param->numColPerSynapse;
    }

    /* bitPlaneMappingMode: keep Param value. Do NOT force to 0 here, otherwise
     * the Analog/Digital PPA summary block at the end never runs. */

    double maxPESizeNM, maxTileSizeCM, numPENM;
    vector<int> markNM;
    vector<int> pipelineSpeedUp;
    markNM = ChipDesignInitialize(inputParameter, tech, cell, false, netStructure, &maxPESizeNM, &maxTileSizeCM, &numPENM);
    pipelineSpeedUp = ChipDesignInitialize(inputParameter, tech, cell, true, netStructure, &maxPESizeNM, &maxTileSizeCM, &numPENM);
    
    double desiredNumTileNM, desiredPESizeNM, desiredNumTileCM, desiredTileSizeCM, desiredPESizeCM;
    int numTileRow, numTileCol;
    
    vector<vector<double> > numTileEachLayer;
    vector<vector<double> > utilizationEachLayer;
    vector<vector<double> > speedUpEachLayer;
    vector<vector<double> > tileLocaEachLayer;
    
    numTileEachLayer = ChipFloorPlan(true, false, false, netStructure, markNM, 
                    maxPESizeNM, maxTileSizeCM, numPENM, pipelineSpeedUp,
                    &desiredNumTileNM, &desiredPESizeNM, &desiredNumTileCM, &desiredTileSizeCM, &desiredPESizeCM, &numTileRow, &numTileCol);    
    
    utilizationEachLayer = ChipFloorPlan(false, true, false, netStructure, markNM, 
                    maxPESizeNM, maxTileSizeCM, numPENM, pipelineSpeedUp,
                    &desiredNumTileNM, &desiredPESizeNM, &desiredNumTileCM, &desiredTileSizeCM, &desiredPESizeCM, &numTileRow, &numTileCol);
    
    speedUpEachLayer = ChipFloorPlan(false, false, true, netStructure, markNM,
                    maxPESizeNM, maxTileSizeCM, numPENM, pipelineSpeedUp,
                    &desiredNumTileNM, &desiredPESizeNM, &desiredNumTileCM, &desiredTileSizeCM, &desiredPESizeCM, &numTileRow, &numTileCol);
                    
    tileLocaEachLayer = ChipFloorPlan(false, false, false, netStructure, markNM,
                    maxPESizeNM, maxTileSizeCM, numPENM, pipelineSpeedUp,
                    &desiredNumTileNM, &desiredPESizeNM, &desiredNumTileCM, &desiredTileSizeCM, &desiredPESizeCM, &numTileRow, &numTileCol);
    
    cout << "------------------------------ FloorPlan --------------------------------" <<  endl;
    cout << endl;
    cout << "Tile and PE size are optimized to maximize memory utilization ( = memory mapped by synapse / total memory on chip)" << endl;
    cout << endl;
    if (!param->novelMapping) {
        cout << "Desired Conventional Mapped Tile Storage Size: " << desiredTileSizeCM << "x" << desiredTileSizeCM << endl;
        cout << "Desired Conventional PE Storage Size: " << desiredPESizeCM << "x" << desiredPESizeCM << endl;
    } else {
        cout << "Desired Conventional Mapped Tile Storage Size: " << desiredTileSizeCM << "x" << desiredTileSizeCM << endl;
        cout << "Desired Conventional PE Storage Size: " << desiredPESizeCM << "x" << desiredPESizeCM << endl;
        cout << "Desired Novel Mapped Tile Storage Size: " << numPENM << "x" << desiredPESizeNM << "x" << desiredPESizeNM << endl;
    }
    cout << "User-defined SubArray Size: " << param->numRowSubArray << "x" << param->numColSubArray << endl;
    cout << endl;
    cout << "----------------- # of tile used for each layer -----------------" <<  endl;
    double totalNumTile = 0;
    for (int i=0; i<netStructure.size(); i++) {
        cout << "layer" << i+1 << ": " << numTileEachLayer[0][i] * numTileEachLayer[1][i] << endl;
        totalNumTile += numTileEachLayer[0][i] * numTileEachLayer[1][i];
    }
    cout << endl;

    bool hasBitSliceThreshold = false;
    for (int i = 0; i < param->bitSliceThresholdPerLayer.size(); i++) {
        if (param->bitSliceThresholdPerLayer[i] >= 0) {
            hasBitSliceThreshold = true;
            break;
        }
    }
    if (hasBitSliceThreshold && param->bitPlaneMappingMode == 0) {
        param->bitPlaneMappingMode = 1;
    }
    if (hasBitSliceThreshold) {
        cout << "----------------- Bit-slice threshold per layer -----------------" <<  endl;
        for (int i = 0; i < param->bitSliceThresholdPerLayer.size(); i++) {
            cout << "layer" << i+1 << ": " << param->bitSliceThresholdPerLayer[i] << endl;
        }
        cout << endl;
    }

    cout << "----------------- Speed-up of each layer ------------------" <<  endl;
    for (int i=0; i<netStructure.size(); i++) {
        cout << "layer" << i+1 << ": " << speedUpEachLayer[0][i] * speedUpEachLayer[1][i] << endl;
    }
    cout << endl;
    
    cout << "----------------- Utilization of each layer ------------------" <<  endl;
    double realMappedMemory = 0;
    for (int i=0; i<netStructure.size(); i++) {
        cout << "layer" << i+1 << ": " << utilizationEachLayer[i][0] << endl;
        realMappedMemory += numTileEachLayer[0][i] * numTileEachLayer[1][i] * utilizationEachLayer[i][0];
    }
    cout << "Memory Utilization of Whole Chip: " << realMappedMemory/totalNumTile*100 << " % " << endl;
    cout << endl;
    cout << "---------------------------- FloorPlan Done ------------------------------" <<  endl;
    cout << endl;
    cout << endl;
    cout << endl;
    
    double numComputation = 0;
    for (int i=0; i<netStructure.size(); i++) {
        numComputation += 2*(netStructure[i][0] * netStructure[i][1] * netStructure[i][2] * netStructure[i][3] * netStructure[i][4] * netStructure[i][5]);
    }

    
    ChipInitialize(inputParameter, tech, cell, netStructure, markNM, numTileEachLayer,
                    numPENM, desiredNumTileNM, desiredPESizeNM, desiredNumTileCM, desiredTileSizeCM, desiredPESizeCM, numTileRow, numTileCol);
            
    double chipHeight, chipWidth, chipArea, chipAreaIC, chipAreaADC, chipAreaAccum, chipAreaOther, chipAreaArray;
    double CMTileheight = 0;
    double CMTilewidth = 0;
    double NMTileheight = 0;
    double NMTilewidth = 0;
    vector<double> chipAreaResults;
    
    chipAreaResults = ChipCalculateArea(inputParameter, tech, cell, desiredNumTileNM, numPENM, desiredPESizeNM, desiredNumTileCM, desiredTileSizeCM, desiredPESizeCM, numTileRow, 
                    &chipHeight, &chipWidth, &CMTileheight, &CMTilewidth, &NMTileheight, &NMTilewidth);     
    
    chipArea = chipAreaResults[0];
    chipAreaIC = chipAreaResults[1];
    chipAreaADC = chipAreaResults[2];
    chipAreaAccum = chipAreaResults[3];
    chipAreaOther = chipAreaResults[4];
    chipAreaArray = chipAreaResults[5];

    double clkPeriod = 0;
    double layerclkPeriod = 0;
    
    double chipReadLatency = 0;
    double chipReadDynamicEnergy = 0;
    double chipLeakageEnergy = 0;
    double chipLeakage = 0;
    double chipbufferLatency = 0;
    double chipbufferReadDynamicEnergy = 0;
    double chipicLatency = 0;
    double chipicReadDynamicEnergy = 0;
    
    double chipLatencyADC = 0;
    double chipLatencyAccum = 0;
    double chipLatencyOther = 0;
    double chipEnergyADC = 0;
    double chipEnergyAccum = 0;
    double chipEnergyOther = 0;
    
    double layerReadLatency = 0;
    double layerReadDynamicEnergy = 0;
    double tileLeakage = 0;
    // Anni update: leakage of SRAM when partial subarray in use
    double tileLeakageSRAMInUse = 0;
    double layerbufferLatency = 0;
    double layerbufferDynamicEnergy = 0;
    double layericLatency = 0;
    double layericDynamicEnergy = 0;
    
    double coreLatencyADC = 0;
    double coreLatencyAccum = 0;
    double coreLatencyOther = 0;
    double coreEnergyADC = 0;
    double coreEnergyAccum = 0;
    double coreEnergyOther = 0;
    
    if (param->synchronous){
        // calculate clkFreq
        for (int i=0; i<netStructure.size(); i++) {     
            // Anni update: add &tileLeakageSRAMInUse
            ChipCalculatePerformance(inputParameter, tech, cell, i, argv[2*i+6], argv[2*i+6], argv[2*i+7], netStructure[i][6],
                        netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                        numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                        &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                        &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, true, &layerclkPeriod);
            if(clkPeriod < layerclkPeriod){
                clkPeriod = layerclkPeriod;
            }           
        }       
        cout<<"clkPeriod: "<<clkPeriod<<endl;
        if(param->clkFreq > 1/clkPeriod){
            param->clkFreq = 1/clkPeriod;
        }
    }

    cout << "-------------------------------------- Hardware Performance --------------------------------------" <<  endl;  
    if (! param->pipeline) {
        // layer-by-layer process
        int originalMemcellType = param->memcelltype;
        int originalNumRowSubArray = param->numRowSubArray;
        int originalNumColSubArray = param->numColSubArray;
        int originalNumColMuxed = param->numColMuxed;
        int originalActivePlaneType = param->activePlaneType;
        if (param->bitPlaneMappingMode) {
            param->numColPerSynapse = 1;
        }
        for (int i=0; i<netStructure.size(); i++) {
            cout << "-------------------- Estimation of Layer " << i+1 << " ----------------------" << endl;
            if (param->bitPlaneMappingMode) {
                // Analog planes
                param->activePlaneType = 1;
                param->numColMuxed = originalNumColMuxed;
                ApplyArrayType(false);
                ChipCalculatePerformance(inputParameter, tech, cell, i, argv[2*i+6], argv[2*i+6], argv[2*i+7], netStructure[i][6],
                            netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                            numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                            &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                            &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, false, &layerclkPeriod);
                double analogReadLatency = layerReadLatency;
                double analogReadDynamicEnergy = layerReadDynamicEnergy;
                double analogBufferLatency = layerbufferLatency;
                double analogBufferDynamicEnergy = layerbufferDynamicEnergy;
                double analogIcLatency = layericLatency;
                double analogIcDynamicEnergy = layericDynamicEnergy;
                double analogCoreLatencyADC = coreLatencyADC;
                double analogCoreLatencyAccum = coreLatencyAccum;
                double analogCoreLatencyOther = coreLatencyOther;
                double analogCoreEnergyADC = coreEnergyADC;
                double analogCoreEnergyAccum = coreEnergyAccum;
                double analogCoreEnergyOther = coreEnergyOther;
                // Digital planes
                param->activePlaneType = 2;
                param->numColMuxed = originalNumColMuxed;
                ApplyArrayType(true);
                ChipCalculatePerformance(inputParameter, tech, cell, i, argv[2*i+6], argv[2*i+6], argv[2*i+7], netStructure[i][6],
                            netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                            numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                            &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                            &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, false, &layerclkPeriod);
                double digitalReadLatency = layerReadLatency;
                double digitalReadDynamicEnergy = layerReadDynamicEnergy;
                double digitalCoreLatencyADC = coreLatencyADC;
                double digitalCoreLatencyAccum = coreLatencyAccum;
                double digitalCoreLatencyOther = coreLatencyOther;
                double digitalCoreEnergyADC = coreEnergyADC;
                double digitalCoreEnergyAccum = coreEnergyAccum;
                double digitalCoreEnergyOther = coreEnergyOther;
                double digitalBufferDynamicEnergy = layerbufferDynamicEnergy;
                double digitalIcDynamicEnergy = layericDynamicEnergy;
                // Combined
                layerReadLatency = MAX(analogReadLatency, digitalReadLatency);
                layerReadDynamicEnergy = analogReadDynamicEnergy + digitalReadDynamicEnergy;
                layerbufferLatency = MAX(analogBufferLatency, layerbufferLatency);
                layerbufferDynamicEnergy = analogBufferDynamicEnergy + layerbufferDynamicEnergy;
                layericLatency = MAX(analogIcLatency, layericLatency);
                layericDynamicEnergy = analogIcDynamicEnergy + layericDynamicEnergy;
                coreLatencyADC = MAX(analogCoreLatencyADC, digitalCoreLatencyADC);
                coreLatencyAccum = MAX(analogCoreLatencyAccum, digitalCoreLatencyAccum);
                coreLatencyOther = MAX(analogCoreLatencyOther, digitalCoreLatencyOther);
                coreEnergyADC = analogCoreEnergyADC + digitalCoreEnergyADC;
                coreEnergyAccum = analogCoreEnergyAccum + digitalCoreEnergyAccum;
                coreEnergyOther = analogCoreEnergyOther + digitalCoreEnergyOther;
                if (param->synchronous) {
                    layerReadLatency *= clkPeriod;
                    layerbufferLatency *= clkPeriod;
                    layericLatency *= clkPeriod;
                    coreLatencyADC *= clkPeriod;
                    coreLatencyAccum *= clkPeriod;
                    coreLatencyOther *= clkPeriod;
                }
                cout << "layer" << i+1 << " Analog   readLatency: " << analogReadLatency*(param->synchronous?clkPeriod:1)*1e9 << "ns, readDynamicEnergy: " << analogReadDynamicEnergy*1e12 << "pJ" << endl;
                if (i == 0) {
                    cout << "  [Energy breakdown Analog] coreADC: " << analogCoreEnergyADC*1e12 << "pJ, coreAccum: " << analogCoreEnergyAccum*1e12 << "pJ, coreOther: " << analogCoreEnergyOther*1e12 << "pJ, buffer: " << analogBufferDynamicEnergy*1e12 << "pJ, ic: " << analogIcDynamicEnergy*1e12 << "pJ" << endl;
                }
                cout << "layer" << i+1 << " Digital  readLatency: " << digitalReadLatency*(param->synchronous?clkPeriod:1)*1e9 << "ns, readDynamicEnergy: " << digitalReadDynamicEnergy*1e12 << "pJ" << endl;
                if (i == 0) {
                    cout << "  [Energy breakdown Digital] coreADC: " << digitalCoreEnergyADC*1e12 << "pJ, coreAccum: " << digitalCoreEnergyAccum*1e12 << "pJ, coreOther: " << digitalCoreEnergyOther*1e12 << "pJ, buffer: " << digitalBufferDynamicEnergy*1e12 << "pJ, ic: " << digitalIcDynamicEnergy*1e12 << "pJ" << endl;
                }
                cout << "layer" << i+1 << " Combined readLatency: " << layerReadLatency*1e9 << "ns, readDynamicEnergy: " << layerReadDynamicEnergy*1e12 << "pJ" << endl;
            } else {
                ChipCalculatePerformance(inputParameter, tech, cell, i, argv[2*i+6], argv[2*i+6], argv[2*i+7], netStructure[i][6],
                            netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                            numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                            &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                            &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, false, &layerclkPeriod);
                if (param->synchronous) {
                    layerReadLatency *= clkPeriod;
                    layerbufferLatency *= clkPeriod;
                    layericLatency *= clkPeriod;
                    coreLatencyADC *= clkPeriod;
                    coreLatencyAccum *= clkPeriod;
                    coreLatencyOther *= clkPeriod;
                }
                cout << "layer" << i+1 << "'s readLatency is: " << layerReadLatency*1e9 << "ns" << endl;
                cout << "layer" << i+1 << "'s readDynamicEnergy is: " << layerReadDynamicEnergy*1e12 << "pJ" << endl;
            }
            
            double numTileOtherLayer = 0;
            double layerLeakageEnergy = 0;      
            for (int j=0; j<netStructure.size(); j++) {
                if (j != i) {
                    numTileOtherLayer += numTileEachLayer[0][j] * numTileEachLayer[1][j];
                }
            }
            layerLeakageEnergy = (numTileOtherLayer * tileLeakage + numTileEachLayer[0][i] * numTileEachLayer[1][i] * tileLeakageSRAMInUse) * layerReadLatency;
            
            cout << "layer" << i+1 << "'s leakagePower is: " << numTileEachLayer[0][i] * numTileEachLayer[1][i] * tileLeakage*1e6 << "uW" << endl;
            cout << "layer" << i+1 << "'s leakageEnergy is: " << layerLeakageEnergy*1e12 << "pJ" << endl;
            cout << "layer" << i+1 << "'s buffer latency is: " << layerbufferLatency*1e9 << "ns" << endl;
            cout << "layer" << i+1 << "'s buffer readDynamicEnergy is: " << layerbufferDynamicEnergy*1e12 << "pJ" << endl;
            cout << "layer" << i+1 << "'s ic latency is: " << layericLatency*1e9 << "ns" << endl;
            cout << "layer" << i+1 << "'s ic readDynamicEnergy is: " << layericDynamicEnergy*1e12 << "pJ" << endl;
            
            cout << endl;
            cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
            cout << endl;
            cout << "----------- ADC (or S/As and precharger for SRAM) readLatency is : " << coreLatencyADC*1e9 << "ns" << endl;
            cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readLatency is : " << coreLatencyAccum*1e9 << "ns" << endl;
            cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readLatency is : " << coreLatencyOther*1e9 << "ns" << endl;
            cout << "----------- ADC (or S/As and precharger for SRAM) readDynamicEnergy is : " << coreEnergyADC*1e12 << "pJ" << endl;
            cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readDynamicEnergy is : " << coreEnergyAccum*1e12 << "pJ" << endl;
            cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readDynamicEnergy is : " << coreEnergyOther*1e12 << "pJ" << endl;
            cout << endl;
            cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
            cout << endl;
            
            chipReadLatency += layerReadLatency;
            chipReadDynamicEnergy += layerReadDynamicEnergy;
            chipLeakageEnergy += layerLeakageEnergy;
            chipLeakage += tileLeakage*numTileEachLayer[0][i] * numTileEachLayer[1][i];
            chipbufferLatency += layerbufferLatency;
            chipbufferReadDynamicEnergy += layerbufferDynamicEnergy;
            chipicLatency += layericLatency;
            chipicReadDynamicEnergy += layericDynamicEnergy;
            
            chipLatencyADC += coreLatencyADC;
            chipLatencyAccum += coreLatencyAccum;
            chipLatencyOther += coreLatencyOther;
            chipEnergyADC += coreEnergyADC;
            chipEnergyAccum += coreEnergyAccum;
            chipEnergyOther += coreEnergyOther;
        }
        if (param->bitPlaneMappingMode) {
            param->memcelltype = originalMemcellType;
            param->numRowSubArray = originalNumRowSubArray;
            param->numColSubArray = originalNumColSubArray;
            param->numColMuxed = originalNumColMuxed;
            param->activePlaneType = originalActivePlaneType;
        }
    } else {
        // pipeline system
        double systemClock = 0;
        int originalMemcellType = param->memcelltype;
        int originalNumRowSubArray = param->numRowSubArray;
        int originalNumColSubArray = param->numColSubArray;
        int originalNumColMuxed = param->numColMuxed;
        int originalActivePlaneType = param->activePlaneType;
        if (param->bitPlaneMappingMode) {
            param->numColPerSynapse = 1;
        }
        
        vector<double> readLatencyPerLayer;
        vector<double> readDynamicEnergyPerLayer;
        vector<double> leakagePowerPerLayer;
        vector<double> bufferLatencyPerLayer;
        vector<double> bufferEnergyPerLayer;
        vector<double> icLatencyPerLayer;
        vector<double> icEnergyPerLayer;
        
        vector<double> coreLatencyADCPerLayer;
        vector<double> coreEnergyADCPerLayer;
        vector<double> coreLatencyAccumPerLayer;
        vector<double> coreEnergyAccumPerLayer;
        vector<double> coreLatencyOtherPerLayer;
        vector<double> coreEnergyOtherPerLayer;
        
        for (int i=0; i<netStructure.size(); i++) {
            double analogReadLatency = 0, analogReadDynamicEnergy = 0, digitalReadLatency = 0, digitalReadDynamicEnergy = 0;
            if (param->bitPlaneMappingMode) {
                param->activePlaneType = 1;
                param->numColMuxed = originalNumColMuxed;
                ApplyArrayType(false);
                ChipCalculatePerformance(inputParameter, tech, cell, i, argv[2*i+6], argv[2*i+6], argv[2*i+7], netStructure[i][6],
                            netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                            numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                            &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                            &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, false, &layerclkPeriod);
                analogReadLatency = layerReadLatency;
                analogReadDynamicEnergy = layerReadDynamicEnergy;
                double analogBufferLatency = layerbufferLatency;
                double analogBufferDynamicEnergy = layerbufferDynamicEnergy;
                double analogIcLatency = layericLatency;
                double analogIcDynamicEnergy = layericDynamicEnergy;
                double analogCoreLatencyADC = coreLatencyADC;
                double analogCoreLatencyAccum = coreLatencyAccum;
                double analogCoreLatencyOther = coreLatencyOther;
                double analogCoreEnergyADC = coreEnergyADC;
                double analogCoreEnergyAccum = coreEnergyAccum;
                double analogCoreEnergyOther = coreEnergyOther;
                param->activePlaneType = 2;
                param->numColMuxed = originalNumColMuxed;
                ApplyArrayType(true);
                ChipCalculatePerformance(inputParameter, tech, cell, i, argv[2*i+6], argv[2*i+6], argv[2*i+7], netStructure[i][6],
                            netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                            numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                            &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                            &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, false, &layerclkPeriod);
                digitalReadLatency = layerReadLatency;
                digitalReadDynamicEnergy = layerReadDynamicEnergy;
                layerReadLatency = MAX(analogReadLatency, layerReadLatency);
                layerReadDynamicEnergy = analogReadDynamicEnergy + layerReadDynamicEnergy;
                layerbufferLatency = MAX(analogBufferLatency, layerbufferLatency);
                layerbufferDynamicEnergy = analogBufferDynamicEnergy + layerbufferDynamicEnergy;
                layericLatency = MAX(analogIcLatency, layericLatency);
                layericDynamicEnergy = analogIcDynamicEnergy + layericDynamicEnergy;
                coreLatencyADC = MAX(analogCoreLatencyADC, coreLatencyADC);
                coreLatencyAccum = MAX(analogCoreLatencyAccum, coreLatencyAccum);
                coreLatencyOther = MAX(analogCoreLatencyOther, coreLatencyOther);
                coreEnergyADC = analogCoreEnergyADC + coreEnergyADC;
                coreEnergyAccum = analogCoreEnergyAccum + coreEnergyAccum;
                coreEnergyOther = analogCoreEnergyOther + coreEnergyOther;
            } else {
                ChipCalculatePerformance(inputParameter, tech, cell, i, argv[2*i+6], argv[2*i+6], argv[2*i+7], netStructure[i][6],
                            netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer,
                            numPENM, desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
                            &layerReadLatency, &layerReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse, &layerbufferLatency, &layerbufferDynamicEnergy, &layericLatency, &layericDynamicEnergy,
                            &coreLatencyADC, &coreLatencyAccum, &coreLatencyOther, &coreEnergyADC, &coreEnergyAccum, &coreEnergyOther, false, &layerclkPeriod);
            }
            if (param->synchronous) {
                layerReadLatency *= clkPeriod;
                layerbufferLatency *= clkPeriod;
                layericLatency *= clkPeriod;
                coreLatencyADC *= clkPeriod;
                coreLatencyAccum *= clkPeriod;
                coreLatencyOther *= clkPeriod;
            }
            if (param->bitPlaneMappingMode) {
                cout << "layer" << i+1 << " Analog   readLatency: " << analogReadLatency*(param->synchronous?clkPeriod:1)*1e9 << "ns, readDynamicEnergy: " << analogReadDynamicEnergy*1e12 << "pJ" << endl;
                cout << "layer" << i+1 << " Digital  readLatency: " << digitalReadLatency*(param->synchronous?clkPeriod:1)*1e9 << "ns, readDynamicEnergy: " << digitalReadDynamicEnergy*1e12 << "pJ" << endl;
                cout << "layer" << i+1 << " Combined readLatency: " << layerReadLatency*1e9 << "ns, readDynamicEnergy: " << layerReadDynamicEnergy*1e12 << "pJ" << endl;
            }
            
            systemClock = MAX(systemClock, layerReadLatency);
            
            readLatencyPerLayer.push_back(layerReadLatency);
            readDynamicEnergyPerLayer.push_back(layerReadDynamicEnergy);
            leakagePowerPerLayer.push_back(numTileEachLayer[0][i] * numTileEachLayer[1][i] * (tileLeakage * (systemClock-readLatencyPerLayer[i]) + tileLeakageSRAMInUse * readLatencyPerLayer[i]) / systemClock);
            bufferLatencyPerLayer.push_back(layerbufferLatency);
            bufferEnergyPerLayer.push_back(layerbufferDynamicEnergy);
            icLatencyPerLayer.push_back(layericLatency);
            icEnergyPerLayer.push_back(layericDynamicEnergy);
            
            coreLatencyADCPerLayer.push_back(coreLatencyADC);
            coreEnergyADCPerLayer.push_back(coreEnergyADC);
            coreLatencyAccumPerLayer.push_back(coreLatencyAccum);
            coreEnergyAccumPerLayer.push_back(coreEnergyAccum);
            coreLatencyOtherPerLayer.push_back(coreLatencyOther);
            coreEnergyOtherPerLayer.push_back(coreEnergyOther);

            cout << "-------------------- Estimation of Layer " << i+1 << " ----------------------" << endl;

            cout << "layer" << i+1 << "'s readLatency is: " << readLatencyPerLayer[i]*1e9 << "ns" << endl;
            cout << "layer" << i+1 << "'s readDynamicEnergy is: " << readDynamicEnergyPerLayer[i]*1e12 << "pJ" << endl;
            cout << "layer" << i+1 << "'s leakagePower is: " << leakagePowerPerLayer[i]*1e6 << "uW" << endl;
            // Anni update: average leakage power considering read latency
            cout << "layer" << i+1 << "'s leakageEnergy is: " << leakagePowerPerLayer[i] * systemClock *1e12 << "pJ" << endl;
            cout << "layer" << i+1 << "'s buffer latency is: " << bufferLatencyPerLayer[i]*1e9 << "ns" << endl;
            cout << "layer" << i+1 << "'s buffer readDynamicEnergy is: " << bufferEnergyPerLayer[i]*1e12 << "pJ" << endl;
            cout << "layer" << i+1 << "'s ic latency is: " << icLatencyPerLayer[i]*1e9 << "ns" << endl;
            cout << "layer" << i+1 << "'s ic readDynamicEnergy is: " << icEnergyPerLayer[i]*1e12 << "pJ" << endl;

            cout << endl;
            cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
            cout << endl;
            cout << "----------- ADC (or S/As and precharger for SRAM) readLatency is : " << coreLatencyADCPerLayer[i]*1e9 << "ns" << endl;
            cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readLatency is : " << coreLatencyAccumPerLayer[i]*1e9 << "ns" << endl;
            cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readLatency is : " << coreLatencyOtherPerLayer[i]*1e9 << "ns" << endl;
            cout << "----------- ADC (or S/As and precharger for SRAM) readDynamicEnergy is : " << coreEnergyADCPerLayer[i]*1e12 << "pJ" << endl;
            cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readDynamicEnergy is : " << coreEnergyAccumPerLayer[i]*1e12 << "pJ" << endl;
            cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readDynamicEnergy is : " << coreEnergyOtherPerLayer[i]*1e12 << "pJ" << endl;
            cout << endl;
            cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
            cout << endl;
            
            chipReadLatency = systemClock;
            chipReadDynamicEnergy += readDynamicEnergyPerLayer[i];
            // Anni update: average leakage power considering read latency
            chipLeakageEnergy += leakagePowerPerLayer[i] * systemClock;
            chipLeakage += leakagePowerPerLayer[i];
            chipbufferLatency = MAX(chipbufferLatency, bufferLatencyPerLayer[i]);
            chipbufferReadDynamicEnergy += bufferEnergyPerLayer[i];
            chipicLatency = MAX(chipicLatency, icLatencyPerLayer[i]);
            chipicReadDynamicEnergy += icEnergyPerLayer[i];
            
            chipLatencyADC = MAX(chipLatencyADC, coreLatencyADCPerLayer[i]);
            chipLatencyAccum = MAX(chipLatencyAccum, coreLatencyAccumPerLayer[i]);
            chipLatencyOther = MAX(chipLatencyOther, coreLatencyOtherPerLayer[i]);
            chipEnergyADC += coreEnergyADCPerLayer[i];
            chipEnergyAccum += coreEnergyAccumPerLayer[i];
            chipEnergyOther += coreEnergyOtherPerLayer[i];
        }
        if (param->bitPlaneMappingMode) {
            param->memcelltype = originalMemcellType;
            param->numRowSubArray = originalNumRowSubArray;
            param->numColSubArray = originalNumColSubArray;
            param->numColMuxed = originalNumColMuxed;
            param->activePlaneType = originalActivePlaneType;
        }
        
        // for (int i=0; i<netStructure.size(); i++) {
            
        //     cout << "-------------------- Estimation of Layer " << i+1 << " ----------------------" << endl;

        //     cout << "layer" << i+1 << "'s readLatency is: " << readLatencyPerLayer[i]*1e9 << "ns" << endl;
        //     cout << "layer" << i+1 << "'s readDynamicEnergy is: " << readDynamicEnergyPerLayer[i]*1e12 << "pJ" << endl;
        //     cout << "layer" << i+1 << "'s leakagePower is: " << leakagePowerPerLayer[i]*1e6 << "uW" << endl;
        //     // Anni update: average leakage power considering read latency
        //     cout << "layer" << i+1 << "'s leakageEnergy is: " << leakagePowerPerLayer[i] * systemClock *1e12 << "pJ" << endl;
        //     cout << "layer" << i+1 << "'s buffer latency is: " << bufferLatencyPerLayer[i]*1e9 << "ns" << endl;
        //     cout << "layer" << i+1 << "'s buffer readDynamicEnergy is: " << bufferEnergyPerLayer[i]*1e12 << "pJ" << endl;
        //     cout << "layer" << i+1 << "'s ic latency is: " << icLatencyPerLayer[i]*1e9 << "ns" << endl;
        //     cout << "layer" << i+1 << "'s ic readDynamicEnergy is: " << icEnergyPerLayer[i]*1e12 << "pJ" << endl;

        //     cout << endl;
        //     cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
        //     cout << endl;
        //     cout << "----------- ADC (or S/As and precharger for SRAM) readLatency is : " << coreLatencyADCPerLayer[i]*1e9 << "ns" << endl;
        //     cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readLatency is : " << coreLatencyAccumPerLayer[i]*1e9 << "ns" << endl;
        //     cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readLatency is : " << coreLatencyOtherPerLayer[i]*1e9 << "ns" << endl;
        //     cout << "----------- ADC (or S/As and precharger for SRAM) readDynamicEnergy is : " << coreEnergyADCPerLayer[i]*1e12 << "pJ" << endl;
        //     cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readDynamicEnergy is : " << coreEnergyAccumPerLayer[i]*1e12 << "pJ" << endl;
        //     cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readDynamicEnergy is : " << coreEnergyOtherPerLayer[i]*1e12 << "pJ" << endl;
        //     cout << endl;
        //     cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
        //     cout << endl;
            
        //     chipReadLatency = systemClock;
        //     chipReadDynamicEnergy += readDynamicEnergyPerLayer[i];
        //     // Anni update: average leakage power considering read latency
        //     chipLeakageEnergy += leakagePowerPerLayer[i] * systemClock;
        //     chipLeakage += leakagePowerPerLayer[i];
        //     chipbufferLatency = MAX(chipbufferLatency, bufferLatencyPerLayer[i]);
        //     chipbufferReadDynamicEnergy += bufferEnergyPerLayer[i];
        //     chipicLatency = MAX(chipicLatency, icLatencyPerLayer[i]);
        //     chipicReadDynamicEnergy += icEnergyPerLayer[i];
            
        //     chipLatencyADC = MAX(chipLatencyADC, coreLatencyADCPerLayer[i]);
        //     chipLatencyAccum = MAX(chipLatencyAccum, coreLatencyAccumPerLayer[i]);
        //     chipLatencyOther = MAX(chipLatencyOther, coreLatencyOtherPerLayer[i]);
        //     chipEnergyADC += coreEnergyADCPerLayer[i];
        //     chipEnergyAccum += coreEnergyAccumPerLayer[i];
        //     chipEnergyOther += coreEnergyOtherPerLayer[i];
        // }
        
    }
    
    cout << "------------------------------ Summary --------------------------------" <<  endl;
    cout << endl;
    cout << "ChipArea : " << chipArea*1e12 << "um^2" << endl;
    cout << "Chip total CIM array : " << chipAreaArray*1e12 << "um^2" << endl;
    cout << "Total IC Area on chip (Global and Tile/PE local): " << chipAreaIC*1e12 << "um^2" << endl;
    cout << "Total ADC (or S/As and precharger for SRAM) Area on chip : " << chipAreaADC*1e12 << "um^2" << endl;
    cout << "Total Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) on chip : " << chipAreaAccum*1e12 << "um^2" << endl;
    cout << "Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, pooling and activation units) : " << chipAreaOther*1e12 << "um^2" << endl;
    cout << endl;
    if (! param->pipeline) {
        if (param->synchronous) cout << "Chip clock period is: " << clkPeriod*1e9 << "ns" <<endl;
        cout << "Chip layer-by-layer readLatency (per image) is: " << chipReadLatency*1e9 << "ns" << endl;
        cout << "Chip total readDynamicEnergy is: " << chipReadDynamicEnergy*1e12 << "pJ" << endl;
        cout << "Chip total leakage Energy is: " << chipLeakageEnergy*1e12 << "pJ" << endl;
        cout << "Chip total leakage Power is: " << chipLeakage*1e6 << "uW" << endl;
        cout << "Chip buffer readLatency is: " << chipbufferLatency*1e9 << "ns" << endl;
        cout << "Chip buffer readDynamicEnergy is: " << chipbufferReadDynamicEnergy*1e12 << "pJ" << endl;
        cout << "Chip ic readLatency is: " << chipicLatency*1e9 << "ns" << endl;
        cout << "Chip ic readDynamicEnergy is: " << chipicReadDynamicEnergy*1e12 << "pJ" << endl;
    } else {
        if (param->synchronous) cout << "Chip clock period is: " << clkPeriod*1e9 << "ns" <<endl;
        cout << "Chip pipeline-system-clock-cycle (per image) is: " << chipReadLatency*1e9 << "ns" << endl;
        cout << "Chip pipeline-system readDynamicEnergy (per image) is: " << chipReadDynamicEnergy*1e12 << "pJ" << endl;
        cout << "Chip pipeline-system leakage Energy (per image) is: " << chipLeakageEnergy*1e12 << "pJ" << endl;
        cout << "Chip pipeline-system leakage Power (per image) is: " << chipLeakage*1e6 << "uW" << endl;
        cout << "Chip pipeline-system buffer readLatency (per image) is: " << chipbufferLatency*1e9 << "ns" << endl;
        cout << "Chip pipeline-system buffer readDynamicEnergy (per image) is: " << chipbufferReadDynamicEnergy*1e12 << "pJ" << endl;
        cout << "Chip pipeline-system ic readLatency (per image) is: " << chipicLatency*1e9 << "ns" << endl;
        cout << "Chip pipeline-system ic readDynamicEnergy (per image) is: " << chipicReadDynamicEnergy*1e12 << "pJ" << endl;
    }
    
    cout << endl;
    cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
    cout << endl;
    cout << "----------- ADC (or S/As and precharger for SRAM) readLatency is : " << chipLatencyADC*1e9 << "ns" << endl;
    cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readLatency is : " << chipLatencyAccum*1e9 << "ns" << endl;
    cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readLatency is : " << chipLatencyOther*1e9 << "ns" << endl;
    cout << "----------- ADC (or S/As and precharger for SRAM) readDynamicEnergy is : " << chipEnergyADC*1e12 << "pJ" << endl;
    cout << "----------- Accumulation Circuits (subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units) readDynamicEnergy is : " << chipEnergyAccum*1e12 << "pJ" << endl;
    cout << "----------- Other Peripheries (e.g. decoders, mux, switchmatrix, buffers, IC, pooling and activation units) readDynamicEnergy is : " << chipEnergyOther*1e12 << "pJ" << endl;
    cout << endl;
    cout << "************************ Breakdown of Latency and Dynamic Energy *************************" << endl;
    cout << endl;
    
    cout << endl;
    cout << "----------------------------- Performance -------------------------------" << endl;
    if (! param->pipeline) {
        if(param->validated){
            cout << "Energy Efficiency TOPS/W (Layer-by-Layer Process): " << numComputation/(chipReadDynamicEnergy*1e12+chipLeakageEnergy*1e12)/param->zeta << endl;    // post-layout energy increase, zeta = 1.23 by default
        }else{
            cout << "Energy Efficiency TOPS/W (Layer-by-Layer Process): " << numComputation/(chipReadDynamicEnergy*1e12+chipLeakageEnergy*1e12) << endl;
        }
        cout << "Throughput TOPS (Layer-by-Layer Process): " << numComputation/(chipReadLatency*1e12) << endl;
        cout << "Throughput FPS (Layer-by-Layer Process): " << 1/(chipReadLatency) << endl;
        cout << "Compute efficiency TOPS/mm^2 (Layer-by-Layer Process): " << numComputation/(chipReadLatency*1e12)/(chipArea*1e6) << endl;
    } else {
        if(param->validated){
            cout << "Energy Efficiency TOPS/W (Pipelined Process): " << numComputation/(chipReadDynamicEnergy*1e12+chipLeakageEnergy*1e12)/param->zeta << endl; // post-layout energy increase, zeta = 1.23 by default
        }else{
            cout << "Energy Efficiency TOPS/W (Pipelined Process): " << numComputation/(chipReadDynamicEnergy*1e12+chipLeakageEnergy*1e12) << endl;
        }
        cout << "Throughput TOPS (Pipelined Process): " << numComputation/(chipReadLatency*1e12) << endl;
        cout << "Throughput FPS (Pipelined Process): " << 1/(chipReadLatency) << endl;
        cout << "Compute efficiency TOPS/mm^2 (Pipelined Process): " << numComputation/(chipReadLatency*1e12)/(chipArea*1e6) << endl;
    }

    if (param->bitPlaneMappingMode) {
        cout << endl;
        cout << "------------------------ Bit-Plane Mapping Summary ------------------------" << endl;
        cout << "Analog memcelltype: " << param->analogMemcellType << ", SubArray: " << param->analogNumRowSubArray << "x" << param->analogNumColSubArray << endl;
        cout << "Digital memcelltype: " << param->digitalMemcellType << ", SubArray: " << param->digitalNumRowSubArray << "x" << param->digitalNumColSubArray << endl;
        cout << endl;
        cout << "(Analog/Digital/Combined per-layer breakdown shown above; chip totals use Combined)" << endl;
        cout << endl;

        PPASummary combinedSummary;
        combinedSummary.chipArea = chipArea;
        combinedSummary.chipAreaArray = chipAreaArray;
        combinedSummary.chipAreaIC = chipAreaIC;
        combinedSummary.chipAreaADC = chipAreaADC;
        combinedSummary.chipAreaAccum = chipAreaAccum;
        combinedSummary.chipAreaOther = chipAreaOther;
        combinedSummary.clkPeriod = clkPeriod;
        combinedSummary.chipReadLatency = chipReadLatency;
        combinedSummary.chipReadDynamicEnergy = chipReadDynamicEnergy;
        combinedSummary.chipLeakageEnergy = chipLeakageEnergy;
        combinedSummary.chipLeakagePower = chipLeakage;
        combinedSummary.chipBufferLatency = chipbufferLatency;
        combinedSummary.chipBufferEnergy = chipbufferReadDynamicEnergy;
        combinedSummary.chipIcLatency = chipicLatency;
        combinedSummary.chipIcEnergy = chipicReadDynamicEnergy;
        combinedSummary.chipLatencyADC = chipLatencyADC;
        combinedSummary.chipLatencyAccum = chipLatencyAccum;
        combinedSummary.chipLatencyOther = chipLatencyOther;
        combinedSummary.chipEnergyADC = chipEnergyADC;
        combinedSummary.chipEnergyAccum = chipEnergyAccum;
        combinedSummary.chipEnergyOther = chipEnergyOther;

        PrintPPASummary(combinedSummary, "Analog + Digital");

        cout << "----------------------------- Performance (Analog + Digital) -------------------------------" << endl;
        if (! param->pipeline) {
            if(param->validated){
                cout << "Energy Efficiency TOPS/W (Layer-by-Layer Process): " << numComputation/(combinedSummary.chipReadDynamicEnergy*1e12+combinedSummary.chipLeakageEnergy*1e12)/param->zeta << endl;
            }else{
                cout << "Energy Efficiency TOPS/W (Layer-by-Layer Process): " << numComputation/(combinedSummary.chipReadDynamicEnergy*1e12+combinedSummary.chipLeakageEnergy*1e12) << endl;
            }
            cout << "Throughput TOPS (Layer-by-Layer Process): " << numComputation/(combinedSummary.chipReadLatency*1e12) << endl;
            cout << "Throughput FPS (Layer-by-Layer Process): " << 1/(combinedSummary.chipReadLatency) << endl;
            cout << "Compute efficiency TOPS/mm^2 (Layer-by-Layer Process): " << numComputation/(combinedSummary.chipReadLatency*1e12)/(combinedSummary.chipArea*1e6) << endl;
        } else {
            if(param->validated){
                cout << "Energy Efficiency TOPS/W (Pipelined Process): " << numComputation/(combinedSummary.chipReadDynamicEnergy*1e12+combinedSummary.chipLeakageEnergy*1e12)/param->zeta << endl;
            }else{
                cout << "Energy Efficiency TOPS/W (Pipelined Process): " << numComputation/(combinedSummary.chipReadDynamicEnergy*1e12+combinedSummary.chipLeakageEnergy*1e12) << endl;
            }
            cout << "Throughput TOPS (Pipelined Process): " << numComputation/(combinedSummary.chipReadLatency*1e12) << endl;
            cout << "Throughput FPS (Pipelined Process): " << 1/(combinedSummary.chipReadLatency) << endl;
            cout << "Compute efficiency TOPS/mm^2 (Pipelined Process): " << numComputation/(combinedSummary.chipReadLatency*1e12)/(combinedSummary.chipArea*1e6) << endl;
        }
        cout << endl;
    }

    cout << "-------------------------------------- Hardware Performance Done --------------------------------------" <<  endl;
    cout << endl;
    auto stop = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::seconds>(stop-start);
    cout << "------------------------------ Simulation Performance --------------------------------" <<  endl;
    cout << "Total Run-time of NeuroSim: " << duration.count() << " seconds" << endl;
    cout << "------------------------------ Simulation Performance --------------------------------" <<  endl;
    
    // debugging code

    /*
    fstream read;
    // read.open("filelocation/filename",fstream::app);    
    read.open("/home/junmo/DNN_NeuroSim_V1.4/Inference_pytorch/NeuroSIM/Data_TechnologyUpdate/overall_metrics.csv",fstream::app); 
    
    // enter the filelocation/filename where you want to store the printed values. 

    read<<param->technode<<", " ;
    read<<param->operationmode<<", ";
    read<<param->memcelltype<<", ";
    read<<param->accesstype<<", ";

    read<<chipArea*1e12<<", "<<chipAreaArray*1e12<<", "<<chipAreaIC*1e12<<", ";
    read<<chipAreaADC*1e12<<", "<<chipAreaAccum*1e12<<", "<<chipAreaOther*1e12<<", ";
    read<<clkPeriod*1e9<<", ";
    read<<chipReadLatency*1e9<<", ";
    read<<chipReadDynamicEnergy*1e12<<", ";
    read<<chipLeakageEnergy*1e12<<", ";
    read<<chipLeakage*1e6<<", ";

    read<<chipbufferLatency*1e9<<", ";
    read<<chipbufferReadDynamicEnergy*1e12<<", ";
    read<<chipicLatency*1e9 <<", ";
    read<<chipicReadDynamicEnergy*1e12 <<", ";

    read<<chipLatencyADC*1e9<<", ";
    read<<chipLatencyAccum*1e9 <<", ";
    read<<chipLatencyOther*1e9 <<", ";
    read<<chipEnergyADC*1e12 <<", ";
    read<<chipEnergyAccum*1e12<<", ";
    read<<chipEnergyOther*1e12<<", ";

    read<<numComputation/(chipReadDynamicEnergy*1e12+chipLeakageEnergy*1e12)/param->zeta<<", ";
    read<<numComputation/(chipReadLatency*1e12)<<", ";
    read<<1/(chipReadLatency) <<", ";
    read<<numComputation/(chipReadLatency*1e12)/(chipArea*1e6) <<", ";
    read<<numComputation<<", ";
    read<< "param->inputtoggle"<<", "<<param->inputtoggle<<", ";
    read<< "param->numRowParallel"<<", "<<param->numRowParallel<<", ";
    read<< "onoff"<<", "<<param->resistanceOn/param->resistanceOff<<", ";
    read<< "levelOutput"<<", "<<param->levelOutput <<", ";
    read<< "CellBit"<<", "<<param->cellBit <<", ";
    read<< "ADCcurrentmode" <<", "<<param->currentMode<<", ";
    read<< "SubArraySize" <<", "<<param->numRowSubArray<<", ";
    read<< "ADCdelay" <<", "<<param->ADClatency<<", ";
    read<< "rowdelay" <<", "<<param->rowdelay<<", ";
    read<< "muxdelay" <<", "<<param->muxdelay<<", ";
    read<<endl;

    */

    return 0;
}

vector<vector<double> > getNetStructure(const string &inputfile) {
    ifstream infile(inputfile.c_str());      
    string inputline;
    string inputval;
    
    int ROWin=0, COLin=0;      
    if (!infile.good()) {        
        cerr << "Error: the input file cannot be opened!" << endl;
        exit(1);
    }else{
        while (getline(infile, inputline, '\n')) {       
            ROWin++;                                
        }
        infile.clear();
        infile.seekg(0, ios::beg);      
        if (getline(infile, inputline, '\n')) {        
            istringstream iss (inputline);      
            while (getline(iss, inputval, ',')) {       
                COLin++;
            }
        }   
    }
    infile.clear();
    infile.seekg(0, ios::beg);          

    vector<vector<double> > netStructure;               
    for (int row=0; row<ROWin; row++) { 
        vector<double> netStructurerow;
        getline(infile, inputline, '\n');             
        istringstream iss;
        iss.str(inputline);
        for (int col=0; col<COLin; col++) {       
            while(getline(iss, inputval, ',')){ 
                istringstream fs;
                fs.str(inputval);
                double f=0;
                fs >> f;                
                netStructurerow.push_back(f);           
            }           
        }       
        netStructure.push_back(netStructurerow);
    }
    infile.close();
    
    return netStructure;
    netStructure.clear();
}   
