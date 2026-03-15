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
*   Pai-Yu Chen	    Email: pchen72 at asu dot edu 
*                    
*   Xiaochen Peng   Email: xpeng15 at asu dot edu
********************************************************************************/

#include <cmath>
#include <iostream>
#include <fstream>
#include <string>
#include <stdlib.h>
#include <vector>
#include <sstream>
#include "MaxPooling.h"
#include "Sigmoid.h"
#include "BitShifter.h"
#include "AdderTree.h"
#include "Buffer.h"
#include "HTree.h"
#include "ProcessingUnit.h"
#include "Tile.h"
#include "constant.h"
#include "formula.h"
#include "Param.h"
#include "Chip.h"
// Anni update
#include "XYBus.h"			  

using namespace std;

extern Param *param;
double globalBusWidth = 0;
int numBufferCore = 0;				  

/* Forward declaration for helper defined later in this file */
vector<vector<double> > LoadInWeightPlaneData(const string &weightfile, int planeIndex, int numRowPerSynapse, double maxConductance, double minConductance);

/*** Circuit Modules ***/
Buffer *globalBuffer;
HTree *GhTree;
// Anni update
XYBus *GBus;							  
AdderTree *Gaccumulation;
Sigmoid *Gsigmoid;
BitShifter *GreLu;
MaxPooling *maxPool;

// Debug flag: print Chip-level accumulation breakdown only once
static bool g_debugChipAccumPrinted = false;
// 当前是否处于时钟计算阶段（供 EstimatePlaneShiftAdd 等静态函数访问）
static bool g_CalculateclkFreq = false;
static bool IsPlaneAnalog(int layer, int planeIndex) {
	int synapseBit = param->synapseBit;
	if (synapseBit <= 0) {
		return false;
	}
	int threshold = -1;
	if (layer >= 0 && layer < (int)param->bitSliceThresholdPerLayer.size()) {
		threshold = param->bitSliceThresholdPerLayer[layer];
	}
	if (threshold < 0) {
		return (param->defaultMemcellType != 1);
	}
	return planeIndex <= threshold;
}

static int GetPlaneCountForLayer(int layer) {
	if (!param->bitPlaneMappingMode) {
		return 1;
	}
	int synapseBit = param->synapseBit;
	if (synapseBit <= 0) {
		return 0;
	}
	int threshold = -1;
	if (layer >= 0 && layer < (int)param->bitSliceThresholdPerLayer.size()) {
		threshold = param->bitSliceThresholdPerLayer[layer];
	}
	if (threshold < 0) {
		bool defaultAnalog = (param->defaultMemcellType != 1);
		if (param->activePlaneType == 1) {
			return defaultAnalog ? synapseBit : 0;
		} else if (param->activePlaneType == 2) {
			return defaultAnalog ? 0 : synapseBit;
		}
		return synapseBit;
	}
	int analogPlanes = threshold + 1;
	if (analogPlanes < 0) {
		analogPlanes = 0;
	}
	if (analogPlanes > synapseBit) {
		analogPlanes = synapseBit;
	}
	int digitalPlanes = synapseBit - analogPlanes;
	if (param->activePlaneType == 1) {
		return analogPlanes;
	} else if (param->activePlaneType == 2) {
		return digitalPlanes;
	}
	return synapseBit;
}

static double GetEffectiveOutCols(const vector<vector<double> > &netStructure, int layer) {
	if (layer < 0 || layer >= (int)netStructure.size()) {
		return 0;
	}
	double outCols = netStructure[layer][5];
	if (!param->bitPlaneMappingMode) {
		return outCols;
	}
	int planeCount = GetPlaneCountForLayer(layer);
	return outCols * planeCount;
}

static void EstimatePlaneShiftAdd(const InputParameter& inputParameter, const Technology& tech, const MemCell& cell,
		int weightMatrixRow, int weightMatrixCol, int numInVector, double *latency, double *energy) {
	*latency = 0;
	*energy = 0;
	if (weightMatrixRow <= 0 || weightMatrixCol <= 0 || numInVector <= 0) {
		return;
	}
	int planeSumBit = param->numBitInput + (int)ceil(log2((double)weightMatrixRow + 1.0));
	if (planeSumBit < 1) {
		planeSumBit = 1;
	}
	int numRead = numInVector;
	if (param->numBitInput > 0) {
		numRead = (int)ceil((double)numInVector/(double)param->numBitInput);
	}
	int numUnit = weightMatrixCol;
	if (numUnit < 1) {
		numUnit = 1;
	}

	if (!g_CalculateclkFreq) {
		cout << "[DEBUG] EstimatePlaneShiftAdd params: weightMatrixRow=" << weightMatrixRow << ", weightMatrixCol=" << weightMatrixCol
		     << ", numInVector=" << numInVector << ", planeSumBit=" << planeSumBit << ", numRead=" << numRead << ", numUnit=" << numUnit
		     << ", BitShifter.numDff=" << (planeSumBit * numUnit) << endl;
	}

	BitShifter shifter(inputParameter, tech, cell);
	shifter.Initialize(numUnit, planeSumBit, param->clkFreq);
	shifter.CalculateArea(0, 1e-3, NONE);  // 必须调用以初始化 DFF 的电容值，否则 CalculatePower 会使用未初始化数据
	shifter.CalculateLatency(numRead);
	shifter.CalculatePower(numRead);

	AdderTree adderTree(inputParameter, tech, cell);
	adderTree.Initialize(1, planeSumBit, numUnit, param->clkFreq);
	adderTree.CalculateArea(0, 1e-3, NONE);  // 必须调用以初始化 Adder 的电容值（需提供 width 或 height，否则会 exit）
	adderTree.CalculateLatency(numRead, numUnit, 0);
	adderTree.CalculatePower(numRead, numUnit);

	*latency = MAX(shifter.readLatency, adderTree.readLatency);
	*energy = shifter.readDynamicEnergy + adderTree.readDynamicEnergy;
	if(!g_CalculateclkFreq){
		cout << "[DEBUG] EstimatePlaneShiftAdd: shifter.readLatency: " << shifter.readLatency*1e9 << "ns, adderTree.readLatency: " << adderTree.readLatency*1e9 << "ns, latency: " << *latency*1e9 << "ns" << endl;
		cout << "[DEBUG] EstimatePlaneShiftAdd: shifter.readDynamicEnergy: " << shifter.readDynamicEnergy*1e12 << "pJ, adderTree.readDynamicEnergy: " << adderTree.readDynamicEnergy*1e12 << "pJ, energy: " << *energy*1e12 << "pJ" << endl;
	}
}


vector<int> ChipDesignInitialize(InputParameter& inputParameter, Technology& tech, MemCell& cell, bool pip, const vector<vector<double> > &netStructure,
					double *maxPESizeNM, double *maxTileSizeCM, double *numPENM){

	globalBuffer = new Buffer(inputParameter, tech, cell);
	GhTree = new HTree(inputParameter, tech, cell);
	// Anni update
	GBus = new XYBus(inputParameter, tech, cell);												
	Gaccumulation = new AdderTree(inputParameter, tech, cell);
	Gsigmoid = new Sigmoid(inputParameter, tech, cell);
	GreLu = new BitShifter(inputParameter, tech, cell);
	maxPool = new MaxPooling(inputParameter, tech, cell);

	int numRowPerSynapse, numColPerSynapse;
	numRowPerSynapse = param->numRowPerSynapse;
	numColPerSynapse = param->numColPerSynapse;
	
	double numLayer, minCube;
	
	// get information of network structure
	numLayer = netStructure.size();
	*maxPESizeNM = 0;
	*maxTileSizeCM = 0;
	*numPENM = 0;

	vector<int> markNM;
	if (param->novelMapping) {
		// define number of PE in COV layers
		int most = 0;
		int numPE = 0;
		for (int i=0; i<numLayer; i++) {
			if (GetEffectiveOutCols(netStructure, i) <= 0) { continue; }
			int temp = netStructure[i][3]*netStructure[i][4];
			int count = 1;
			for (int j=0; j<numLayer; j++) {
				if (GetEffectiveOutCols(netStructure, j) <= 0) { continue; }
				if (temp == netStructure[j][3]*netStructure[j][4] && temp!=1) {
					count ++;
				}
				if (most < count) {
					most = count;
					numPE = temp;
				}
			}
		}
		*numPENM = numPE;

		// mark the layers that use novel mapping
		for (int i=0; i<numLayer; i++) {
			double effectiveOut = GetEffectiveOutCols(netStructure, i);
			if (effectiveOut <= 0) {
				markNM.push_back(0);
				continue;
			}

			if ((netStructure[i][3]*netStructure[i][4]== (*numPENM))
				// large Cov layers use novel mapping
				&&(netStructure[i][2]*netStructure[i][3]*netStructure[i][4]*numRowPerSynapse >= param->numRowSubArray)) {
				markNM.push_back(1);
				minCube = pow(2, ceil((double) log2((double) effectiveOut*(double) numColPerSynapse) ) );
				*maxPESizeNM = max(minCube, (*maxPESizeNM));
			} else {
				// small Cov layers and FC layers use conventional mapping
				markNM.push_back(0);
				minCube = pow(2, ceil((double) log2((double) effectiveOut*(double) numColPerSynapse) ) );
				*maxTileSizeCM = max(minCube, (*maxTileSizeCM));
			}
		}
		


	} else {
		// all layers use conventional mapping
		for (int i=0; i<numLayer; i++) {
			double effectiveOut = GetEffectiveOutCols(netStructure, i);
			if (effectiveOut <= 0) {
				markNM.push_back(0);
				continue;
			}
			markNM.push_back(0);
			minCube = pow(2, ceil((double) log2((double) effectiveOut*(double) numColPerSynapse) ) );
			*maxTileSizeCM = max(minCube, (*maxTileSizeCM));
		}
	}
	
	// for pipeline system
	vector<int> pipelineSpeedUp;
	if (param->pipeline) {
		// find max and min IFM size --> define how much the system can be speed-up
		int maxIFMSize = netStructure[0][0];
		int minIFMSize = maxIFMSize;
		for (int i=0; i<numLayer; i++) {
			if (netStructure[i][3] != 1) {
				int thisIFMSize = netStructure[i][0];
				if (thisIFMSize < minIFMSize) {
					minIFMSize = thisIFMSize;
				}
			}
		}
		
		// justify the speed-up degree is necessary
		int maxSpeedUpDegree = int(maxIFMSize/minIFMSize);
		if (maxSpeedUpDegree < param->speedUpDegree) {
			cout << "User assigned speed-up degree is larger than the upper bound (where no idle period during the whole process) " << endl;
			param->speedUpDegree = maxSpeedUpDegree;
			cout << "The speed-up degree is auto-assigned as the upper bound (where no idle period during the whole process) " << endl;
		}
		// define the pipeline speed-up
		int boundIFMSize = ceil((double) maxIFMSize/(param->speedUpDegree));
		for (int i=0; i<numLayer; i++) {
			int speedUp = ceil((double) pow((netStructure[i][0]/boundIFMSize), 2));
			pipelineSpeedUp.push_back(speedUp);
		}
	}
	
	if (pip) {
		return pipelineSpeedUp;
	} else {
		return markNM;
	}
}


vector<vector<double> > ChipFloorPlan(bool findNumTile, bool findUtilization, bool findSpeedUp, const vector<vector<double> > &netStructure, const vector<int > &markNM, 
					double maxPESizeNM, double maxTileSizeCM, double numPENM, const vector<int> &pipelineSpeedUp,
					double *desiredNumTileNM, double *desiredPESizeNM, double *desiredNumTileCM, double *desiredTileSizeCM, double *desiredPESizeCM, int *numTileRow, int *numTileCol) {
	
	
	int numRowPerSynapse, numColPerSynapse;
	numRowPerSynapse = param->numRowPerSynapse;
	numColPerSynapse = param->numColPerSynapse;
	
	double maxUtilizationNM = 0;
	double maxUtilizationCM = 0;
	
	vector<vector<double> > peDup;
	vector<vector<double> > subArrayDup;
	vector<vector<double> > numTileEachLayer;
	vector<vector<double> > utilizationEachLayer;
	vector<vector<double> > speedUpEachLayer;
	
	*desiredNumTileNM = 0;
	*desiredPESizeNM = 0;
	*desiredNumTileCM = 0;
	*desiredTileSizeCM = 0;
	*desiredPESizeCM = 0;
	*numTileRow = 0;
	*numTileCol = 0;

	if (param->novelMapping) {		// Novel Mapping
		if (maxPESizeNM < 2*param->numRowSubArray) {
			cout << "ERROR: SubArray Size is too large, which break the chip hierarchey, please decrease the SubArray size! " << endl;
		}else{
		
			/*** Tile Design ***/
			*desiredPESizeNM = MAX(maxPESizeNM, 2*param->numRowSubArray);
			vector<double> initialDesignNM;
			initialDesignNM = TileDesignNM((*desiredPESizeNM), markNM, netStructure, numRowPerSynapse, numColPerSynapse, numPENM);
			*desiredNumTileNM = initialDesignNM[0];

			for (double thisPESize = MAX(maxPESizeNM, 2*param->numRowSubArray); thisPESize> 2*param->numRowSubArray; thisPESize/=2) {
				// for layers use novel mapping
				double thisUtilization = 0;
				vector<double> thisDesign;
				thisDesign = TileDesignNM(thisPESize, markNM, netStructure, numRowPerSynapse, numColPerSynapse, numPENM);
				thisUtilization = thisDesign[2];
				if (thisUtilization > maxUtilizationNM) {
					maxUtilizationNM = thisUtilization;
					*desiredPESizeNM = thisPESize;
					*desiredNumTileNM = thisDesign[0];
				}
			}
			*desiredTileSizeCM = MAX(maxTileSizeCM, 4*param->numRowSubArray);
			vector<double> initialDesignCM;
			initialDesignCM = TileDesignCM((*desiredTileSizeCM), markNM, netStructure, numRowPerSynapse, numColPerSynapse);
			*desiredNumTileCM = initialDesignCM[0];
			for (double thisTileSize = MAX(maxTileSizeCM, 4*param->numRowSubArray); thisTileSize > 4*param->numRowSubArray; thisTileSize/=2) {
				// for layers use conventional mapping
				double thisUtilization = 0;
				vector<double> thisDesign;
				thisDesign = TileDesignCM(thisTileSize, markNM, netStructure, numRowPerSynapse, numColPerSynapse);
				thisUtilization = thisDesign[2];
				if (thisUtilization > maxUtilizationCM) {
					maxUtilizationCM = thisUtilization;
					*desiredTileSizeCM = thisTileSize;
					*desiredNumTileCM = thisDesign[0];
				}
			}
			*desiredPESizeCM = (*desiredTileSizeCM)/2;
			/*** PE Design ***/
			for (double thisPESize = (*desiredTileSizeCM)/2; thisPESize > 2*param->numRowSubArray; thisPESize/=2) {
				// define PE Size for layers use conventional mapping
				double thisUtilization = 0;
				vector<vector<double> > thisDesign;
				thisDesign = PEDesign(true, thisPESize, (*desiredTileSizeCM), (*desiredNumTileCM), markNM, netStructure, numRowPerSynapse, numColPerSynapse);
				thisUtilization = thisDesign[1][0];
				if (thisUtilization > maxUtilizationCM) {
					maxUtilizationCM = thisUtilization;
					*desiredPESizeCM = thisPESize;
				}
			}
			peDup = PEDesign(false, (*desiredPESizeCM), (*desiredTileSizeCM), (*desiredNumTileCM), markNM, netStructure, numRowPerSynapse, numColPerSynapse);
			/*** SubArray Duplication ***/
			subArrayDup = SubArrayDup((*desiredPESizeCM), (*desiredPESizeNM), markNM, netStructure, numRowPerSynapse, numColPerSynapse);
			/*** Design SubArray ***/
			numTileEachLayer = OverallEachLayer(false, false, peDup, subArrayDup, pipelineSpeedUp, (*desiredTileSizeCM), (*desiredPESizeNM), markNM, netStructure, numRowPerSynapse, numColPerSynapse, numPENM);
			utilizationEachLayer = OverallEachLayer(true, false, peDup, subArrayDup, pipelineSpeedUp, (*desiredTileSizeCM), (*desiredPESizeNM), markNM, netStructure, numRowPerSynapse, numColPerSynapse, numPENM);
			speedUpEachLayer = OverallEachLayer(false, true, peDup, subArrayDup, pipelineSpeedUp, (*desiredTileSizeCM), (*desiredPESizeNM), markNM, netStructure, numRowPerSynapse, numColPerSynapse, numPENM);
		}
	} else {   // all Conventional Mapping
		if (maxTileSizeCM < 4*param->numRowSubArray) {
			cout << "ERROR: SubArray Size is too large, which break the chip hierarchey, please decrease the SubArray size! " << endl;
		} else {
			/*** Tile Design ***/
			*desiredTileSizeCM = MAX(maxTileSizeCM, 4*param->numRowSubArray);
			vector<double> initialDesign;
			initialDesign = TileDesignCM((*desiredTileSizeCM), markNM, netStructure, numRowPerSynapse, numColPerSynapse);
			*desiredNumTileCM = initialDesign[0];
			for (double thisTileSize = MAX(maxTileSizeCM, 4*param->numRowSubArray); thisTileSize > 4*param->numRowSubArray; thisTileSize/=2) {
				// for layers use conventional mapping
				double thisUtilization = 0;
				vector<double> thisDesign;
				thisDesign = TileDesignCM(thisTileSize, markNM, netStructure, numRowPerSynapse, numColPerSynapse);
				thisUtilization = thisDesign[2];
				if (thisUtilization > maxUtilizationCM) {
					maxUtilizationCM = thisUtilization;
					*desiredTileSizeCM = thisTileSize;
					*desiredNumTileCM = thisDesign[0];
				}
			}
			*desiredPESizeCM = (*desiredTileSizeCM)/2;
			/*** PE Design ***/
			for (double thisPESize = (*desiredTileSizeCM)/2; thisPESize > 2*param->numRowSubArray; thisPESize/=2) {
				// define PE Size for layers use conventional mapping
				double thisUtilization = 0;
				vector<vector<double> > thisDesign;
				thisDesign = PEDesign(true, thisPESize, (*desiredTileSizeCM), (*desiredNumTileCM), markNM, netStructure, numRowPerSynapse, numColPerSynapse);
				thisUtilization = thisDesign[1][0];
				if (thisUtilization > maxUtilizationCM) {
					maxUtilizationCM = thisUtilization;
					*desiredPESizeCM = thisPESize;
				}
			}
			peDup = PEDesign(false, (*desiredPESizeCM), (*desiredTileSizeCM), (*desiredNumTileCM), markNM, netStructure, numRowPerSynapse, numColPerSynapse);
			/*** SubArray Duplication ***/
			subArrayDup = SubArrayDup((*desiredPESizeCM), 0, markNM, netStructure, numRowPerSynapse, numColPerSynapse);
			/*** Design SubArray ***/
			numTileEachLayer = OverallEachLayer(false, false, peDup, subArrayDup, pipelineSpeedUp, (*desiredTileSizeCM), 0, markNM, netStructure, numRowPerSynapse, numColPerSynapse, numPENM);
			utilizationEachLayer = OverallEachLayer(true, false, peDup, subArrayDup, pipelineSpeedUp, (*desiredTileSizeCM), 0, markNM, netStructure, numRowPerSynapse, numColPerSynapse, numPENM);
			speedUpEachLayer = OverallEachLayer(false, true, peDup, subArrayDup, pipelineSpeedUp, (*desiredTileSizeCM), 0, markNM, netStructure, numRowPerSynapse, numColPerSynapse, numPENM);
		}
	}
	
	if (param->pipeline) {
		// update # of tile for pipeline system design
		*desiredNumTileCM = 0;
		*desiredNumTileNM = 0;
		for (int i=0; i<netStructure.size(); i++) {
			if (markNM[i] == 0) {
				*desiredNumTileCM = (*desiredNumTileCM) + numTileEachLayer[0][i]*numTileEachLayer[1][i];
			} else {
				*desiredNumTileNM = (*desiredNumTileNM) + numTileEachLayer[0][i]*numTileEachLayer[1][i];
			}
		}
	}
	
	*numTileRow = ceil((double)sqrt((double)(*desiredNumTileCM)+(double)(*desiredNumTileNM)));
	*numTileCol = ceil((double)((*desiredNumTileCM)+(*desiredNumTileNM))/(double)(*numTileRow));
	
	vector<vector<double> > tileLocaEachLayer;	// start location of each layer
	vector<double> tileLocaEachLayerRow;
	vector<double> tileLocaEachLayerCol;
	double thisTileTotal;
	for (int i=0; i<netStructure.size(); i++) {
		if (i==0) {
			tileLocaEachLayerRow.push_back(0);
			tileLocaEachLayerCol.push_back(0);
		} else {
			thisTileTotal += numTileEachLayer[0][i]*numTileEachLayer[1][i];
			tileLocaEachLayerRow.push_back((int)thisTileTotal/(*numTileRow));
			tileLocaEachLayerCol.push_back((int)thisTileTotal%(*numTileRow));
		}
	}
	tileLocaEachLayer.push_back(tileLocaEachLayerRow);
	tileLocaEachLayer.push_back(tileLocaEachLayerCol);
	
	if (findNumTile) {
		return numTileEachLayer;
	} else if (findUtilization) {
		return utilizationEachLayer;
	} else if (findSpeedUp) {
		return speedUpEachLayer;
	} else {
		return tileLocaEachLayer;
	}
	peDup.clear();
	subArrayDup.clear();
	numTileEachLayer.clear();
	utilizationEachLayer.clear();
	speedUpEachLayer.clear();
}


void ChipInitialize(InputParameter& inputParameter, Technology& tech, MemCell& cell, const vector<vector<double> > &netStructure, const vector<int > &markNM, const vector<vector<double> > &numTileEachLayer,
					double numPENM, double desiredNumTileNM, double desiredPESizeNM, double desiredNumTileCM, double desiredTileSizeCM, double desiredPESizeCM, int numTileRow, int numTileCol) { 

	/*** Initialize Tile ***/
	TileInitialize(inputParameter, tech, cell, numPENM, desiredPESizeNM, ceil((double)(desiredTileSizeCM)/(double)(desiredPESizeCM)), desiredPESizeCM);

	// find max layer and define the global buffer: enough to hold the max layer inputs
	double maxLayerInput = 0;
	// find max # tiles needed to be added at the same time
	double maxTileAdded = 0;
	for (int i=0; i<netStructure.size(); i++) {
		if (GetEffectiveOutCols(netStructure, i) <= 0) {
			continue;
		}
		double input = netStructure[i][0]*netStructure[i][1]*netStructure[i][2];  // IFM_Row * IFM_Column * IFM_depth
		if (! param->pipeline) {
			if (input > maxLayerInput) {
				maxLayerInput = input;
			}
			if (markNM[i] == 0) {
				globalBusWidth += (desiredTileSizeCM)+(desiredTileSizeCM)/param->numColMuxed;
			} else {
				globalBusWidth += (desiredPESizeNM)*ceil((double)sqrt(numPENM))+(desiredPESizeNM)*ceil((double)sqrt(numPENM))/param->numColMuxed;
			}
		} else {
			maxLayerInput += netStructure[i][0]*netStructure[i][1]*netStructure[i][2]/2;
			if (markNM[i] == 0) {
				globalBusWidth += ((desiredTileSizeCM)+(desiredTileSizeCM)/param->numColMuxed)*numTileEachLayer[0][i]*numTileEachLayer[1][i];
			} else {
				globalBusWidth += ((desiredPESizeNM)*ceil((double)sqrt(numPENM))+(desiredPESizeNM)*ceil((double)sqrt(numPENM))/param->numColMuxed)*numTileEachLayer[0][i]*numTileEachLayer[1][i];
			}
		}
		
		
		if (numTileEachLayer[0][i] > maxTileAdded) {
			maxTileAdded = numTileEachLayer[0][i];
		}
	}
	// have to limit the global bus width --> cannot grow dramatically with num of tile
	while (globalBusWidth > param->maxGlobalBusWidth) {
		globalBusWidth /= 2;
	}
	
	// define bufferSize for inference operation
	
	// 230920 update
	int bufferSize;
	if (param->sync_data_transfer) {
		bufferSize = param->numBitInput*maxLayerInput*2;
	}
	else {
		bufferSize = param->numBitInput*maxLayerInput;	
	}

	//globalBuffer->Initialize(param->numBitInput*maxLayerInput, globalBusWidth, 1, param->unitLengthWireResistance, param->clkFreq, param->globalBufferType);
	numBufferCore = ceil((double) bufferSize/((double) param->globalBufferCoreSizeRow*(double) param->globalBufferCoreSizeCol));
	//numBufferCore = ceil(1.5*numBufferCore);
	
	// 230920 update
	if (param->sync_data_transfer) {
		globalBuffer->Initialize((param->globalBufferCoreSizeRow*param->globalBufferCoreSizeCol), globalBusWidth, 1, param->unitLengthWireResistance, param->clkFreq, param->globalBufferType);
	}
	else {
		globalBuffer->Initialize((param->globalBufferCoreSizeRow*param->globalBufferCoreSizeCol), param->globalBufferCoreSizeCol, 1, param->unitLengthWireResistance, param->clkFreq, param->globalBufferType);
	}

	// maxPool->Initialize(param->numBitInput, 2*2, (desiredTileSizeCM), param->clkFreq);
	// 230920 update
	maxPool->Initialize(param->numBitInput, 2*2,  max((desiredTileSizeCM/(double) param->numColMuxed), desiredPESizeNM/(double) param->numColMuxed), param->clkFreq);
	
	// Anni update
	if (param->globalBusType) {
	
		// 230920 update
		double areaNMTile, areaCMTile;
		double NMheight, NMwidth, CMheight, CMwidth;

		if (param->novelMapping) {
			areaNMTile = TileCalculateArea(numPENM, desiredPESizeNM, true, &NMheight, &NMwidth)[5];
			areaCMTile = TileCalculateArea(pow(ceil((double) desiredTileSizeCM/(double) desiredPESizeCM), 2), desiredPESizeCM, false, &CMheight, &CMwidth)[5];
			
			// assigning # of NM tiles for CM tiles		
			double eq_CMT = areaNMTile; 
			double index = 1; 

			if ( eq_CMT < areaCMTile) {
				while (eq_CMT < areaCMTile )
					{	
						index = index + 1; 
						eq_CMT = index * areaNMTile; 
					}
			}

			int total_eq_NMT = index * desiredNumTileCM +  desiredNumTileNM;
			double row_tile_number = total_eq_NMT * 2.0;
			double column_tile_number = 1.0 ;
			double periphery = 0;
			
			while ( ((double)(row_tile_number-column_tile_number)/(double)row_tile_number) > 0.2  ) {

					periphery = total_eq_NMT * 2;
					for (int m=1; m<=floor((double) total_eq_NMT/2.0); m++) {
						if ((total_eq_NMT % m == 0) && ((m + (double)total_eq_NMT/(double)m) < periphery)) 
							{ periphery = m + (double) total_eq_NMT/(double) m; 
							row_tile_number = (double) total_eq_NMT/(double) m; 
							column_tile_number = m;
							}
					}
					
				if (((double)(row_tile_number-column_tile_number)/(double)row_tile_number) > 0.2) total_eq_NMT = total_eq_NMT + 1;

			}

			param->totaltile_num = total_eq_NMT;
			if (param->sync_data_transfer) GhTree->Initialize(row_tile_number, column_tile_number, param->globalBusDelayTolerance, globalBusWidth, param->clkFreq);
			else GhTree->Initialize((numTileRow), (numTileCol), param->globalBusDelayTolerance, globalBusWidth, param->clkFreq);
		} else {
			GhTree->Initialize((numTileRow), (numTileCol), param->globalBusDelayTolerance, globalBusWidth, param->clkFreq);
		}
	
	} else {
		GBus->Initialize((numTileRow), (numTileCol), param->globalBusDelayTolerance, globalBusWidth, param->clkFreq);
	}
	
	//activation inside Tile or outside?
	if (param->chipActivation) {
		// Anni update: numBitSubarrayOutput
		int numBitSubarrayOutput = 0;
		if (param->parallelRead) {		
			numBitSubarrayOutput = log2((double)param->levelOutput)+ceil(log2(ceil(param->numRowSubArray/param->numRowParallel)))+param->numBitInput+(param->numColPerSynapse-1)*param->cellBit+1;
		} else{
			numBitSubarrayOutput = ceil(log2((double)param->numRowSubArray))+param->cellBit+param->numBitInput+(param->numColPerSynapse-1)*param->cellBit+1;
		}

		int maxThroughputTile, maxAddFromSubArray;
		if (param->novelMapping) {
			// 230920 update
			maxThroughputTile = (int) max((desiredTileSizeCM), ceil((desiredPESizeNM)));
			// maxThroughputTile = (int) max((desiredTileSizeCM), ceil((double)sqrt(numPENM))*(desiredPESizeNM));
			maxAddFromSubArray = (int) max(ceil((double)(desiredPESizeCM)/(double)param->numRowSubArray), ceil((double)(desiredPESizeNM)/(double)param->numRowSubArray));   // from subArray to ProcessingUnit
			maxAddFromSubArray *= (int) max(ceil((double)(desiredTileSizeCM)/(double)(desiredPESizeCM)), ceil((double)sqrt(numPENM)));    // from ProcessingUnit to Tile
			if (param->pipeline) {
				maxThroughputTile *= (netStructure.size()+1);
				maxAddFromSubArray *= (netStructure.size()+1);
			}
			// Anni update
			Gaccumulation->Initialize((int) maxTileAdded, numBitSubarrayOutput+ceil(log2((double) maxAddFromSubArray)), ceil((double) maxThroughputTile/(double) param->numColMuxed), param->clkFreq);

			if (param->reLu) {
				GreLu->Initialize(ceil((double) maxThroughputTile/(double) param->numColMuxed), param->numBitInput, param->clkFreq);
			} else {
				// 1.4 update; Anni update
				Gsigmoid->Initialize(param->Activationtype, param->numBitInput, numBitSubarrayOutput+ceil(log2((double) maxAddFromSubArray))+ceil(log2((double) maxTileAdded)), 
									ceil((double) maxThroughputTile/(double) param->numColMuxed), param->clkFreq);
			}
		} else {
			maxAddFromSubArray = (int) ceil((double)(desiredPESizeCM)/(double)param->numRowSubArray);   // from subArray to ProcessingUnit
			maxAddFromSubArray *= (int) ceil((double)(desiredTileSizeCM)/(double)(desiredPESizeCM));    // from ProcessingUnit to Tile
			if (param->pipeline) {
				maxAddFromSubArray *= (netStructure.size()+1);
			}
			// Anni update
			Gaccumulation->Initialize((int) maxTileAdded, numBitSubarrayOutput+ceil(log2((double)maxAddFromSubArray)), ceil((double)(desiredTileSizeCM)/(double)param->numColMuxed), param->clkFreq);

			if (param->reLu) {
				GreLu->Initialize(ceil((double)(desiredTileSizeCM)/(double)param->numColMuxed), param->numBitInput, param->clkFreq);
			} else {
				// 1.4 update; Anni update
				Gsigmoid->Initialize(param->Activationtype, param->numBitInput, numBitSubarrayOutput+ceil(log2((double) maxAddFromSubArray))+ceil(log2((double) maxTileAdded)), 
									ceil((double) (desiredTileSizeCM)/(double) param->numColMuxed), param->clkFreq);
			}
		}
	} else {   // activation inside tiles
		int maxThroughputTile;
		if (param->novelMapping) {

			// 230920 update
			maxThroughputTile = (int) max((desiredTileSizeCM), ceil((desiredPESizeNM)));
			if (param->pipeline) {
				maxThroughputTile *= (netStructure.size()+1);
			}
			// Anni update
			Gaccumulation->Initialize((int) maxTileAdded, param->numBitInput, ceil((double) maxThroughputTile/(double) param->numColMuxed), param->clkFreq);
		} else {
			// Anni update
			Gaccumulation->Initialize((int) maxTileAdded, param->numBitInput, ceil((double) (desiredTileSizeCM)/(double) param->numColMuxed), param->clkFreq);
		}
	}
}



vector<double> ChipCalculateArea(InputParameter& inputParameter, Technology& tech, MemCell& cell, double desiredNumTileNM, double numPENM, double desiredPESizeNM, double desiredNumTileCM, double desiredTileSizeCM, 
						double desiredPESizeCM, int numTileRow, double *height, double *width, double *CMTileheight, double *CMTilewidth, double *NMTileheight, double *NMTilewidth) {
	
	vector<double> areaResults;
	
	double area = 0;
	double areaIC = 0;
	double areaADC = 0;
	double areaAccum = 0;
	double areaOther = 0;
	double areaArray = 0;
	
	double NMheight = 0;
	double NMwidth = 0;
	double CMheight = 0;
	double CMwidth = 0;
	
	*NMTileheight = 0;
	*NMTilewidth = 0;
	*CMTileheight = 0;
	*CMTilewidth = 0;
	*height = 0;
	*width = 0;
	
	vector<double> areaCMTile;
	vector<double> areaNMTile;
	
	if (param->novelMapping) {
		areaNMTile = TileCalculateArea(numPENM, desiredPESizeNM, true, &NMheight, &NMwidth);
		double NMTileArea = areaNMTile[0];
		double NMTileAreaIC = areaNMTile[1];
		double NMTileAreaADC = areaNMTile[2];
		double NMTileAreaAccum = areaNMTile[3];
		double NMTileAreaOther = areaNMTile[4];
		double NMTileAreaArray = areaNMTile[5];

		// 230920 update
		if (param->sync_data_transfer) area += NMTileArea*param->totaltile_num;
		else area += NMTileArea*desiredNumTileNM;

		areaIC += NMTileAreaIC*desiredNumTileNM;
		areaADC += NMTileAreaADC*desiredNumTileNM;
		areaAccum += NMTileAreaAccum*desiredNumTileNM;
		areaOther += NMTileAreaOther*desiredNumTileNM;
		
		// 230920 update
		if (param->sync_data_transfer) areaArray += NMTileAreaArray*param->totaltile_num;
		else areaArray += NMTileAreaArray*desiredNumTileNM;	
		
		
		*NMTileheight = NMheight;
		*NMTilewidth = NMwidth;
	}
	areaCMTile = TileCalculateArea(pow(ceil((double) desiredTileSizeCM/(double) desiredPESizeCM), 2), desiredPESizeCM, false, &CMheight, &CMwidth);
	
	double CMTileArea = areaCMTile[0];
	double CMTileAreaIC = areaCMTile[1];
	double CMTileAreaADC = areaCMTile[2];
	double CMTileAreaAccum = areaCMTile[3];
	double CMTileAreaOther = areaCMTile[4];
	double CMTileAreaArray = areaCMTile[5];

	// 230920 update
	if (param->sync_data_transfer) area += 0;
	else area += CMTileArea*desiredNumTileCM;

	
	areaIC += CMTileAreaIC*desiredNumTileCM;
	areaADC += CMTileAreaADC*desiredNumTileCM;
	areaAccum += CMTileAreaAccum*desiredNumTileCM;
	areaOther += CMTileAreaOther*desiredNumTileCM;
	
	if (param->sync_data_transfer) areaArray += 0;
	else areaArray += CMTileAreaArray*desiredNumTileCM;
	
	*CMTileheight = CMheight;
	*CMTilewidth = CMwidth;
	
	// global buffer is made up by multiple cores
	globalBuffer->CalculateArea(numTileRow*max(NMheight, CMheight), NULL, NONE);
	double globalBufferArea = globalBuffer->area*numBufferCore;
	double globalBufferHeight = numTileRow*max(NMheight, CMheight);
	double globalBufferWidth = globalBufferArea/globalBufferHeight;														
	// Anni update
	if (param->globalBusType) {
		GhTree->CalculateArea(max(NMheight, CMheight), max(NMwidth, CMwidth), param->treeFoldedRatio);
		area += GhTree->area;
		areaIC += GhTree->area;
	} else {													
		GBus->CalculateArea(max(NMheight, CMheight), max(NMwidth, CMwidth), param->treeFoldedRatio);
		area += GBus->area;
		areaIC += GBus->area;
	}
	maxPool->CalculateUnitArea(NONE);
	maxPool->CalculateArea(globalBufferWidth);
	Gaccumulation->CalculateArea(NULL, globalBufferHeight/3, NONE);
	
	double areaGreLu = 0;
	double areaGsigmoid = 0;
	
	if (param->chipActivation) {
		if (param->reLu) {
			GreLu->CalculateArea(NULL, globalBufferWidth/3, NONE);
			area += GreLu->area;
			areaGreLu += GreLu->area;
		} else {
			Gsigmoid->CalculateUnitArea(NONE);
			Gsigmoid->CalculateArea(NULL, globalBufferWidth/3, NONE);
			area += Gsigmoid->area;
			areaGsigmoid += Gsigmoid->area;
		}
	}
	
	// Anni update: GhTree->area added before
	area += globalBufferArea + maxPool->area + Gaccumulation->area;
	
	areaResults.push_back(area);
	areaResults.push_back(areaIC);
	areaResults.push_back(areaADC);
	areaResults.push_back(areaAccum + Gaccumulation->area);
	areaResults.push_back(areaOther + globalBufferArea + maxPool->area + areaGreLu + areaGsigmoid);
	areaResults.push_back(areaArray);
	
	*height = sqrt(area);
	*width = area/(*height);
	
	return areaResults;
}

static void ChipCalculatePerformanceWithMemory(InputParameter& inputParameter, Technology& tech, MemCell& cell, int layerNumber, bool followedByMaxPool,
							const vector<vector<double> > &netStructure, const vector<int> &markNM, const vector<vector<double> > &numTileEachLayer, const vector<vector<double> > &utilizationEachLayer,
							const vector<vector<double> > &speedUpEachLayer, const vector<vector<double> > &tileLocaEachLayer, double numPENM, double desiredPESizeNM, double desiredTileSizeCM,
							double desiredPESizeCM, double CMTileheight, double CMTilewidth, double NMTileheight, double NMTilewidth,
							const vector<vector<double> > &inputVector, const vector<vector<double> > &newMemory, int weightMatrixRow, int weightMatrixCol,
							double *readLatency, double *readDynamicEnergy, double *leakage, double *leakageSRAMInUse, double *bufferLatency, double *bufferDynamicEnergy, double *icLatency, double *icDynamicEnergy,
							double *coreLatencyADC, double *coreLatencyAccum, double *coreLatencyOther, double *coreEnergyADC, double *coreEnergyAccum, double *coreEnergyOther,
							bool includePostOps, bool CalculateclkFreq, double *clkPeriod) {

	int numRowPerSynapse, numColPerSynapse;
	numRowPerSynapse = param->numRowPerSynapse;
	numColPerSynapse = param->numColPerSynapse;

	*readLatency = 0;
	*readDynamicEnergy = 0;
	*leakage = 0;
	// Anni update
	*leakageSRAMInUse = 0;
	*bufferLatency = 0;
	*bufferDynamicEnergy = 0;
	*icLatency = 0;
	*icDynamicEnergy = 0;

	*coreEnergyADC = 0;
	*coreEnergyAccum = 0;
	*coreEnergyOther = 0;
	*coreLatencyADC = 0;
	*coreLatencyAccum = 0;
	*coreLatencyOther = 0;

	double tileLeakage = 0;
	// Anni update
	double tileLeakageSRAMInUse = 0;

	// Anni update: update Clock frequency
	if(!CalculateclkFreq) {
		globalBuffer->clkFreq = param->clkFreq;
		GhTree->clkFreq = param->clkFreq;
		GBus->clkFreq = param->clkFreq;
		Gaccumulation->clkFreq = param->clkFreq;
		Gsigmoid->clkFreq = param->clkFreq;
		GreLu->clkFreq = param->clkFreq;
		maxPool->clkFreq = param->clkFreq;
	}

	int l = layerNumber;
	int numInVector = (netStructure[l][0]-netStructure[l][3]+1)/netStructure[l][7]*(netStructure[l][1]-netStructure[l][4]+1)/netStructure[l][7];

	// 230920 update
	int totalNumTile = 0;
	int totalInput=0;

	for (int i=0; i<netStructure.size(); i++) {
		totalNumTile += numTileEachLayer[0][i] * numTileEachLayer[1][i];
		if (markNM[l]==0){
			totalInput += netStructure[l][2]*netStructure[l][3]*netStructure[l][4] * (netStructure[l][0]-netStructure[l][3]+1)/netStructure[l][7]*(netStructure[l][1]-netStructure[l][4]+1)/netStructure[l][7];
		}
		else {
			totalInput += netStructure[l][2]*netStructure[l][4] * (netStructure[l][0]-netStructure[l][3]+1)/netStructure[l][7]*(netStructure[l][1]-netStructure[l][4]+1)/netStructure[l][7];
		}

	}
	// Anni update:
	double totalnumTileRow = ceil((double)sqrt(totalNumTile));
	double totalnumTileCol = ceil((double)(totalNumTile)/(double)(totalnumTileRow));

	if (markNM[l] == 0) {   // conventional mapping
		for (int i=0; i<ceil((double) netStructure[l][2]*(double) netStructure[l][3]*(double) netStructure[l][4]*(double) numRowPerSynapse/desiredTileSizeCM); i++) {       // # of tiles in row
			for (int j=0; j<ceil((double) weightMatrixCol/(double) desiredTileSizeCM); j++) {   // # of tiles in Column

				double tileReadLatency = 0;
				double tileReadDynamicEnergy = 0;
				double tilebufferLatency = 0;
				double tilebufferDynamicEnergy = 0;
				double tileicLatency = 0;
				double tileicDynamicEnergy = 0;
				double tileLatencyADC = 0;
				double tileLatencyAccum = 0;
				double tileLatencyOther = 0;
				double tileEnergyADC = 0;
				double tileEnergyAccum = 0;
				double tileEnergyOther = 0;

				int numRowMatrix = min(desiredTileSizeCM, weightMatrixRow-i*desiredTileSizeCM);
				int numColMatrix = min(desiredTileSizeCM, weightMatrixCol-j*desiredTileSizeCM);

				// assign weight and input to specific tile
				vector<vector<double> > tileMemory;
				tileMemory = CopyArray(newMemory, i*desiredTileSizeCM, j*desiredTileSizeCM, numRowMatrix, numColMatrix);

				vector<vector<double> > tileInput;
				tileInput = CopyInput(inputVector, i*desiredTileSizeCM, numInVector*param->numBitInput, numRowMatrix);

				// Anni update: add &tileLeakageSRAMInUse
				TileCalculatePerformance(tileMemory, tileMemory, tileInput, markNM[l], ceil((double)desiredTileSizeCM/(double)desiredPESizeCM), desiredPESizeCM, speedUpEachLayer[0][l], speedUpEachLayer[1][l],
									numRowMatrix, numColMatrix, numInVector*param->numBitInput, cell, &tileReadLatency, &tileReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse,
									&tilebufferLatency, &tilebufferDynamicEnergy, &tileicLatency, &tileicDynamicEnergy,
									&tileLatencyADC, &tileLatencyAccum, &tileLatencyOther, &tileEnergyADC, &tileEnergyAccum, &tileEnergyOther, CalculateclkFreq, clkPeriod);

				*readLatency = MAX(tileReadLatency, (*readLatency));
				*readDynamicEnergy += tileReadDynamicEnergy;
				*bufferLatency = MAX(tilebufferLatency, (*bufferLatency));
				*bufferDynamicEnergy += tilebufferDynamicEnergy;
				*icLatency = MAX(tileicLatency, (*icLatency));
				*icDynamicEnergy += tileicDynamicEnergy;

				*coreLatencyADC = MAX(tileLatencyADC, (*coreLatencyADC));
				*coreLatencyAccum = MAX(tileLatencyAccum, (*coreLatencyAccum));
				*coreLatencyOther = MAX(tileLatencyOther, (*coreLatencyOther));

				*coreEnergyADC += tileEnergyADC;
				*coreEnergyAccum += tileEnergyAccum;
				*coreEnergyOther += tileEnergyOther;

				// Optional: first few tiles debug print
				if (!CalculateclkFreq && !g_debugChipAccumPrinted && i == 0 && j < 3) {
					cout << "[Debug] Layer " << l+1 << " Tile(" << i << "," << j << ") tileEnergyAccum = " << tileEnergyAccum << " J" << endl;
				}
			}
		}
		if(!CalculateclkFreq){
			if (includePostOps && param->chipActivation) {
				if (param->reLu) {
					GreLu->CalculateLatency(ceil(numInVector*netStructure[l][5]/(double) GreLu->numUnit));
					GreLu->CalculatePower(ceil(numInVector*netStructure[l][5]/(double) GreLu->numUnit));

					// 230920 update
					if (!param->sync_data_transfer) {
					*readLatency += GreLu->readLatency;
					*coreLatencyOther += GreLu->readLatency;
					}

					*readDynamicEnergy += GreLu->readDynamicEnergy;
					*coreEnergyOther += GreLu->readDynamicEnergy;

				} else {
					Gsigmoid->CalculateLatency(ceil(numInVector*netStructure[l][5]/Gsigmoid->numEntry));
					Gsigmoid->CalculatePower(ceil(numInVector*netStructure[l][5]/Gsigmoid->numEntry));

					// 230920 update
					if (!param->sync_data_transfer) {
					*readLatency += Gsigmoid->readLatency;
					*coreLatencyOther += Gsigmoid->readLatency;
					}

					*readDynamicEnergy += Gsigmoid->readDynamicEnergy;

					*coreEnergyOther += Gsigmoid->readDynamicEnergy;
				}
			}

			if (numTileEachLayer[0][l] > 1) {
				// 230920 update
				Gaccumulation->CalculateLatency(ceil(weightMatrixCol/numColPerSynapse  *(numInVector/(double) Gaccumulation->numAdderTree)), numTileEachLayer[0][l], 0);
				Gaccumulation->CalculatePower(ceil(weightMatrixCol/numColPerSynapse  *(numInVector/(double) Gaccumulation->numAdderTree)), numTileEachLayer[0][l]);

				*readDynamicEnergy += Gaccumulation->readDynamicEnergy;

				// 230920 update
				if (!param->sync_data_transfer) {
				*readLatency += Gaccumulation->readLatency;
				*coreLatencyAccum += Gaccumulation->readLatency;
				}
				*coreEnergyAccum += Gaccumulation->readDynamicEnergy;

				if (!CalculateclkFreq && !g_debugChipAccumPrinted) {
					cout << "[Debug] Layer " << l+1 << " Global Gaccumulation energy = " << Gaccumulation->readDynamicEnergy << " J" << endl;
				}
			}
		}
	} else {   // novel mapping
		for (int i=0; i<ceil((double) netStructure[l][2]*(double) numRowPerSynapse/(double) desiredPESizeNM); i++) {       // # of tiles in row
			for (int j=0; j<ceil((double) weightMatrixCol/(double) desiredPESizeNM); j++) {   // # of tiles in Column

				double tileReadLatency = 0;
				double tileReadDynamicEnergy = 0;
				double tilebufferLatency = 0;
				double tilebufferDynamicEnergy = 0;
				double tileicLatency = 0;
				double tileicDynamicEnergy = 0;
				double tileLatencyADC = 0;
				double tileLatencyAccum = 0;
				double tileLatencyOther = 0;
				double tileEnergyADC = 0;
				double tileEnergyAccum = 0;
				double tileEnergyOther = 0;

				int numRowMatrix = min(desiredPESizeNM, weightMatrixRow-i*desiredPESizeNM);
				int numColMatrix = min(desiredPESizeNM, weightMatrixCol-j*desiredPESizeNM);

				// assign weight and input to specific tile
				vector<vector<double> > tileMemory;
				tileMemory = CopyArray(newMemory, i*desiredPESizeNM, j*desiredPESizeNM, numRowMatrix, numColMatrix);

				vector<vector<double> > tileInput;
				tileInput = CopyInput(inputVector, i*desiredPESizeNM, numInVector*param->numBitInput, numRowMatrix);

				// Anni update: add &tileLeakageSRAMInUse
				TileCalculatePerformance(tileMemory, tileMemory, tileInput, markNM[l], numPENM, desiredPESizeNM, speedUpEachLayer[0][l], speedUpEachLayer[1][l],
									numRowMatrix, numColMatrix, numInVector*param->numBitInput, cell, &tileReadLatency, &tileReadDynamicEnergy, &tileLeakage, &tileLeakageSRAMInUse,
									&tilebufferLatency, &tilebufferDynamicEnergy, &tileicLatency, &tileicDynamicEnergy,
									&tileLatencyADC, &tileLatencyAccum, &tileLatencyOther, &tileEnergyADC, &tileEnergyAccum, &tileEnergyOther, CalculateclkFreq, clkPeriod);

				*readLatency = MAX(tileReadLatency, (*readLatency));
				*readDynamicEnergy += tileReadDynamicEnergy;
				*bufferLatency = MAX(tilebufferLatency, (*bufferLatency));
				*bufferDynamicEnergy += tilebufferDynamicEnergy;
				*icLatency = MAX(tileicLatency, (*icLatency));
				*icDynamicEnergy += tileicDynamicEnergy;

				*coreLatencyADC = MAX(tileLatencyADC, (*coreLatencyADC));
				*coreLatencyAccum = MAX(tileLatencyAccum, (*coreLatencyAccum));
				*coreLatencyOther = MAX(tileLatencyOther, (*coreLatencyOther));

				*coreEnergyADC += tileEnergyADC;
				*coreEnergyAccum += tileEnergyAccum;
				*coreEnergyOther += tileEnergyOther;
			}
		}
		if (!CalculateclkFreq) {
			if (includePostOps && param->chipActivation) {
				if (param->reLu) {
					GreLu->CalculateLatency(ceil(numInVector*netStructure[l][5]/(double) GreLu->numUnit));
					GreLu->CalculatePower(ceil(numInVector*netStructure[l][5]/(double) GreLu->numUnit));

					// 230920 update
					if (!param->sync_data_transfer) {
					*readLatency += GreLu->readLatency;
					*coreLatencyOther += GreLu->readLatency;
					}

					*readDynamicEnergy += GreLu->readDynamicEnergy;
					*coreEnergyOther += GreLu->readDynamicEnergy;
				} else {
					Gsigmoid->CalculateLatency(ceil(numInVector*netStructure[l][5]/Gsigmoid->numEntry));
					Gsigmoid->CalculatePower(ceil(numInVector*netStructure[l][5]/Gsigmoid->numEntry));

					// 230920 update
					if (!param->sync_data_transfer) {
					*readLatency += Gsigmoid->readLatency;
					*coreLatencyOther += Gsigmoid->readLatency;
					}

					*readDynamicEnergy += Gsigmoid->readDynamicEnergy;

					*coreEnergyOther += Gsigmoid->readDynamicEnergy;
				}
			}

			if (numTileEachLayer[0][l] > 1) {
				// 230920 update
				Gaccumulation->CalculateLatency(ceil(weightMatrixCol/numColPerSynapse*(numInVector/(double) Gaccumulation->numAdderTree)), numTileEachLayer[0][l], 0);
				Gaccumulation->CalculatePower(ceil(weightMatrixCol/numColPerSynapse*(numInVector/(double) Gaccumulation->numAdderTree)), numTileEachLayer[0][l]);

				// 230920 update
				if (!param->sync_data_transfer) {
				*readLatency += Gaccumulation->readLatency;
				*coreLatencyAccum += Gaccumulation->readLatency;
				}

				*readDynamicEnergy += Gaccumulation->readDynamicEnergy;
				*coreEnergyAccum += Gaccumulation->readDynamicEnergy;
			}
		}
	}

	if (includePostOps && !CalculateclkFreq){
		if (!param->chipActivation){
			double numOutput = numInVector*netStructure[l][5];
			double numOutputperTile = ceil(numOutput/(numTileEachLayer[0][l]*numTileEachLayer[1][l]));
			// pooling layers is conv + pooling + activation
			if (followedByMaxPool) {
				maxPool->CalculateLatency(1e20, maxPool->capLoad,numOutputperTile);
				maxPool->CalculatePower(numOutputperTile);
				if (!param->sync_data_transfer) {
				*readLatency += maxPool->readLatency;
				*coreLatencyOther += maxPool->readLatency;
				}
				*readDynamicEnergy += maxPool->readDynamicEnergy;
				*coreEnergyOther += maxPool->readDynamicEnergy;
			}
		}
	}

	// One-shot summary for Chip-level per-layer accumulation energy
	if (!CalculateclkFreq && !g_debugChipAccumPrinted) {
		cout << "===== Chip Accumulation Energy Breakdown (per-layer summary) =====" << endl;
		cout << "  Layer " << l+1 << " coreEnergyAccum (layer) : " << *coreEnergyAccum << " J" << endl;
		cout << "===================================================================" << endl;
		g_debugChipAccumPrinted = true;
	}

	if (!param->pipeline) {
		if (includePostOps) {
			if (param->globalBusType) {
				GhTree->CalculateLatency(0,0,numTileEachLayer[0][l],numTileEachLayer[1][l],  NMTileheight, NMTilewidth, numInVector);
				GhTree->CalculatePower(0,0,numTileEachLayer[0][l],numTileEachLayer[1][l], NMTileheight, NMTilewidth, numInVector*param->numBitInput, numInVector);
			} else {
				/* 
				 * Global XYBus: assume tiles of this layer are placed as evenly as possible
				 * on a 2D grid. Use a near-square layout so that X/Y 方向的总线长度接近均衡。
				 */
				int tileCountLayer = (int)(numTileEachLayer[0][l] * numTileEachLayer[1][l]);
				if (tileCountLayer < 1) {
					tileCountLayer = 1;
				}
				int busRows = (int)ceil(sqrt((double)tileCountLayer));
				int busCols = (int)ceil((double)tileCountLayer / (double)busRows);

				int x_end = busCols - 1;   // 最右侧列索引
				int y_init = 0;           // 从第 0 行开始

				// 取 CM/NM 中较大的 tile 尺寸，做一个保守估计
				double unitHeightBus = max(CMTileheight, NMTileheight);
				double unitWidthBus  = max(CMTilewidth,  NMTilewidth);

				// 这一层总输出神经元数
				double numOutput = numInVector * netStructure[l][5];
				double numOutputperTile = ceil(numOutput / (numTileEachLayer[0][l]*numTileEachLayer[1][l]));
				// 假设每个输出用 param->numBitInput bit 表示（或者你有独立的 activation bit 参数可以替换）
				double bitsPerOutput = param->numBitInput;
				// 输入方向：从 tile 到 global buffer
				double numBitInputTotal  = numOutputperTile * bitsPerOutput;
				double numReadInput      = numBitInputTotal / GBus->busWidth;
				// 输出方向：可以先近似为同样规模的数据搬运
				double numBitOutputTotal = numBitInputTotal;
				double numReadOutput     = numBitOutputTotal / GBus->busWidth;
				double numBitInput  = numBitInputTotal;
				double numBitOutput = numBitOutputTotal;

				GBus->CalculateLatency(x_end, y_init, unitHeightBus, unitWidthBus, numReadInput, numReadOutput);
				GBus->CalculatePower(x_end, y_init, unitHeightBus, unitWidthBus, numBitInput, numBitOutput);
			}

			*bufferLatency += globalBuffer->readLatency + globalBuffer->writeLatency;
			*icLatency += GhTree->readLatency + GBus->readLatency;
			*readLatency += globalBuffer->readLatency + globalBuffer->writeLatency + GhTree->readLatency + GBus->readLatency;
			*coreLatencyOther += globalBuffer->readLatency + globalBuffer->writeLatency + GhTree->readLatency + GBus->readLatency;

			*bufferDynamicEnergy += globalBuffer->readDynamicEnergy + globalBuffer->writeDynamicEnergy;
			//Anni update

			*icDynamicEnergy += GhTree->readDynamicEnergy + GBus->readDynamicEnergy;


			*readDynamicEnergy += globalBuffer->readDynamicEnergy + globalBuffer->writeDynamicEnergy + GhTree->readDynamicEnergy + GBus->readDynamicEnergy;

			*coreEnergyOther += globalBuffer->readDynamicEnergy + globalBuffer->writeDynamicEnergy + GhTree->readDynamicEnergy + GBus->readDynamicEnergy;
		}

		*leakage = tileLeakage;
		// Anni update
		*leakageSRAMInUse = tileLeakageSRAMInUse;
	}
}

// Anni update: add double *leakageSRAMInUse
double ChipCalculatePerformance(InputParameter& inputParameter, Technology& tech, MemCell& cell, int layerNumber, const string &newweightfile, const string &oldweightfile, const string &inputfile, bool followedByMaxPool, 
						const vector<vector<double> > &netStructure, const vector<int> &markNM, const vector<vector<double> > &numTileEachLayer, const vector<vector<double> > &utilizationEachLayer, 
						const vector<vector<double> > &speedUpEachLayer, const vector<vector<double> > &tileLocaEachLayer, double numPENM, double desiredPESizeNM, double desiredTileSizeCM, 
						double desiredPESizeCM, double CMTileheight, double CMTilewidth, double NMTileheight, double NMTilewidth,
						double *readLatency, double *readDynamicEnergy, double *leakage, double *leakageSRAMInUse, double *bufferLatency, double *bufferDynamicEnergy, double *icLatency, double *icDynamicEnergy, 
						double *coreLatencyADC, double *coreLatencyAccum, double *coreLatencyOther, double *coreEnergyADC, double *coreEnergyAccum, double *coreEnergyOther, bool CalculateclkFreq, double *clkPeriod) {
	g_CalculateclkFreq = CalculateclkFreq;
	int numRowPerSynapse, numColPerSynapse;
	numRowPerSynapse = param->numRowPerSynapse;
	numColPerSynapse = param->numColPerSynapse;
	
	// only get performance of single layer
	int l = layerNumber;
	if (netStructure[l][5] <= 0) {
		*readLatency = 0;
		*readDynamicEnergy = 0;
		*leakage = 0;
		*leakageSRAMInUse = 0;
		*bufferLatency = 0;
		*bufferDynamicEnergy = 0;
		*icLatency = 0;
		*icDynamicEnergy = 0;
		*coreEnergyADC = 0;
		*coreEnergyAccum = 0;
		*coreEnergyOther = 0;
		*coreLatencyADC = 0;
		*coreLatencyAccum = 0;
		*coreLatencyOther = 0;
		return 0;
	}

	if (!param->bitPlaneMappingMode) {
		// get weight matrix file Size
		int weightMatrixRow = netStructure[l][2]*netStructure[l][3]*netStructure[l][4]*numRowPerSynapse;
		int weightMatrixCol = netStructure[l][5]*numColPerSynapse;

		vector<vector<double> > inputVector;
		inputVector = LoadInInputData(inputfile);
		vector<vector<double> > newMemory;
		newMemory = LoadInWeightData(newweightfile, numRowPerSynapse, numColPerSynapse, param->maxConductance, param->minConductance);

		ChipCalculatePerformanceWithMemory(inputParameter, tech, cell, l, followedByMaxPool,
				netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer, numPENM,
				desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
				inputVector, newMemory, weightMatrixRow, weightMatrixCol,
				readLatency, readDynamicEnergy, leakage, leakageSRAMInUse, bufferLatency, bufferDynamicEnergy, icLatency, icDynamicEnergy,
				coreLatencyADC, coreLatencyAccum, coreLatencyOther, coreEnergyADC, coreEnergyAccum, coreEnergyOther, true, CalculateclkFreq, clkPeriod);
		return 0;
	}

	int originalNumColPerSynapse = param->numColPerSynapse;
	param->numColPerSynapse = 1;

	int weightMatrixRow = netStructure[l][2]*netStructure[l][3]*netStructure[l][4]*numRowPerSynapse;
	int weightMatrixCol = netStructure[l][5];
	vector<vector<double> > inputVector;
	inputVector = LoadInInputData(inputfile);

	double maxReadLatency = 0;
	double maxBufferLatency = 0;
	double maxIcLatency = 0;
	double maxCoreLatencyADC = 0;
	double maxCoreLatencyAccum = 0;
	double maxCoreLatencyOther = 0;
	double totalReadDynamicEnergy = 0;
	double totalBufferDynamicEnergy = 0;
	double totalIcDynamicEnergy = 0;
	double totalCoreEnergyADC = 0;
	double totalCoreEnergyAccum = 0;
	double totalCoreEnergyOther = 0;
	double planeLeakage = 0;
	double planeLeakageSRAMInUse = 0;

	int planeCount = 0;
	int synapseBit = param->synapseBit;

	for (int b = 0; b < synapseBit; b++) {
		bool planeAnalog = IsPlaneAnalog(l, b);
		if (param->activePlaneType == 1 && !planeAnalog) {
			continue;
		}
		if (param->activePlaneType == 2 && planeAnalog) {
			continue;
		}
		planeCount++;
		param->currentPlaneIndex = b;	// 供 PE 级 PlaneShiftAdd 使用
		vector<vector<double> > planeMemory = LoadInWeightPlaneData(newweightfile, b, numRowPerSynapse, param->maxConductance, param->minConductance);

		double planeReadLatency = 0;
		double planeReadDynamicEnergy = 0;
		double planeLeakagePower = 0;
		double planeLeakagePowerInUse = 0;
		double planeBufferLatency = 0;
		double planeBufferDynamicEnergy = 0;
		double planeIcLatency = 0;
		double planeIcDynamicEnergy = 0;
		double planeCoreLatencyADC = 0;
		double planeCoreLatencyAccum = 0;
		double planeCoreLatencyOther = 0;
		double planeCoreEnergyADC = 0;
		double planeCoreEnergyAccum = 0;
		double planeCoreEnergyOther = 0;

		ChipCalculatePerformanceWithMemory(inputParameter, tech, cell, l, followedByMaxPool,
				netStructure, markNM, numTileEachLayer, utilizationEachLayer, speedUpEachLayer, tileLocaEachLayer, numPENM,
				desiredPESizeNM, desiredTileSizeCM, desiredPESizeCM, CMTileheight, CMTilewidth, NMTileheight, NMTilewidth,
				inputVector, planeMemory, weightMatrixRow, weightMatrixCol,
				&planeReadLatency, &planeReadDynamicEnergy, &planeLeakagePower, &planeLeakagePowerInUse,
				&planeBufferLatency, &planeBufferDynamicEnergy, &planeIcLatency, &planeIcDynamicEnergy,
				&planeCoreLatencyADC, &planeCoreLatencyAccum, &planeCoreLatencyOther,
				&planeCoreEnergyADC, &planeCoreEnergyAccum, &planeCoreEnergyOther, false, CalculateclkFreq, clkPeriod);

		maxReadLatency = MAX(maxReadLatency, planeReadLatency);
		maxBufferLatency = MAX(maxBufferLatency, planeBufferLatency);
		maxIcLatency = MAX(maxIcLatency, planeIcLatency);
		maxCoreLatencyADC = MAX(maxCoreLatencyADC, planeCoreLatencyADC);
		maxCoreLatencyAccum = MAX(maxCoreLatencyAccum, planeCoreLatencyAccum);
		maxCoreLatencyOther = MAX(maxCoreLatencyOther, planeCoreLatencyOther);

		totalReadDynamicEnergy += planeReadDynamicEnergy;
		totalBufferDynamicEnergy += planeBufferDynamicEnergy;
		totalIcDynamicEnergy += planeIcDynamicEnergy;
		totalCoreEnergyADC += planeCoreEnergyADC;
		totalCoreEnergyAccum += planeCoreEnergyAccum;
		totalCoreEnergyOther += planeCoreEnergyOther;

		planeLeakage = planeLeakagePower;
		planeLeakageSRAMInUse = planeLeakagePowerInUse;
	}

	if (planeCount == 0) {
		*readLatency = 0;
		*readDynamicEnergy = 0;
		*leakage = 0;
		*leakageSRAMInUse = 0;
		*bufferLatency = 0;
		*bufferDynamicEnergy = 0;
		*icLatency = 0;
		*icDynamicEnergy = 0;
		*coreEnergyADC = 0;
		*coreEnergyAccum = 0;
		*coreEnergyOther = 0;
		*coreLatencyADC = 0;
		*coreLatencyAccum = 0;
		*coreLatencyOther = 0;
		param->numColPerSynapse = originalNumColPerSynapse;
		return 0;
	}

	int numInVector = (netStructure[l][0]-netStructure[l][3]+1)/netStructure[l][7]*(netStructure[l][1]-netStructure[l][4]+1)/netStructure[l][7];
	// PlaneShiftAdd 已在 PE 级执行，不再在 Chip 层重复累加
	*readLatency = maxReadLatency;
	*bufferLatency = maxBufferLatency;
	*icLatency = maxIcLatency;
	*coreLatencyADC = maxCoreLatencyADC;
	//DEBUG
	if(!CalculateclkFreq){
	cout << "maxCoreLatencyAccum: " << maxCoreLatencyAccum*1e9 << "ns" << endl;
	}
	*coreLatencyAccum = maxCoreLatencyAccum;
	*coreLatencyOther = maxCoreLatencyOther;

	*readDynamicEnergy = totalReadDynamicEnergy;
	*bufferDynamicEnergy = totalBufferDynamicEnergy;
	*icDynamicEnergy = totalIcDynamicEnergy;
	*coreEnergyADC = totalCoreEnergyADC;
	// DEBUG
	if(!CalculateclkFreq){
		cout << "totalCoreEnergyAccum: " << totalCoreEnergyAccum*1e12 << "pJ" << endl;
	}
	*coreEnergyAccum = totalCoreEnergyAccum;
	*coreEnergyOther = totalCoreEnergyOther;

	if (!CalculateclkFreq && !g_debugChipAccumPrinted) {
		cout << "===== Chip Bit-Plane Accumulation Breakdown (first layer) =====" << endl;
		cout << "  from planes (totalCoreEnergyAccum, 含 PE 级 PlaneShiftAdd): " << totalCoreEnergyAccum << " J" << endl;
		cout << "  coreEnergyAccum (total): " << (*coreEnergyAccum) << " J" << endl;
		cout << "===============================================================" << endl;
		// Identify source of 10^197: print energy breakdown when any component is abnormally large (>1e50 J or inf/nan)
		bool abnormal = (totalReadDynamicEnergy > 1e50 || totalCoreEnergyADC > 1e50 || totalCoreEnergyOther > 1e50 ||
			totalBufferDynamicEnergy > 1e50 || totalIcDynamicEnergy > 1e50 || totalCoreEnergyAccum > 1e50 ||
			!isfinite(totalReadDynamicEnergy) || !isfinite(totalCoreEnergyADC));
		if (abnormal) {
			cout << "===== [ABNORMAL] Energy source (first plane-type, >1e-5 J) =====" << endl;
			cout << "  totalReadDynamicEnergy: " << totalReadDynamicEnergy << " J (" << totalReadDynamicEnergy*1e12 << " pJ)" << endl;
			cout << "  totalCoreEnergyADC: " << totalCoreEnergyADC << " J" << endl;
			cout << "  totalCoreEnergyAccum: " << totalCoreEnergyAccum << " J" << endl;
			cout << "  totalCoreEnergyOther: " << totalCoreEnergyOther << " J" << endl;
			cout << "  totalBufferDynamicEnergy: " << totalBufferDynamicEnergy << " J" << endl;
			cout << "  totalIcDynamicEnergy: " << totalIcDynamicEnergy << " J" << endl;
			cout << "  (PlaneShiftAdd 已计入 totalCoreEnergyAccum)" << endl;
			cout << "===============================================================" << endl;
		}
		g_debugChipAccumPrinted = true;
	}

	if (!CalculateclkFreq) {
		if (param->chipActivation) {
			if (param->reLu) {
				GreLu->CalculateLatency(ceil(numInVector*netStructure[l][5]/(double) GreLu->numUnit));
				GreLu->CalculatePower(ceil(numInVector*netStructure[l][5]/(double) GreLu->numUnit));
				if (!param->sync_data_transfer) {
				*readLatency += GreLu->readLatency;
				*coreLatencyOther += GreLu->readLatency;
				}
				*readDynamicEnergy += GreLu->readDynamicEnergy;
				*coreEnergyOther += GreLu->readDynamicEnergy;
			} else {
				Gsigmoid->CalculateLatency(ceil(numInVector*netStructure[l][5]/Gsigmoid->numEntry));
				Gsigmoid->CalculatePower(ceil(numInVector*netStructure[l][5]/Gsigmoid->numEntry));
				if (!param->sync_data_transfer) {
				*readLatency += Gsigmoid->readLatency;
				*coreLatencyOther += Gsigmoid->readLatency;
				}
				*readDynamicEnergy += Gsigmoid->readDynamicEnergy;
				*coreEnergyOther += Gsigmoid->readDynamicEnergy;
			}
		} else {
			double numOutput = numInVector*netStructure[l][5];
			double numOutputperTile = ceil(numOutput/(numTileEachLayer[0][l]*numTileEachLayer[1][l]));
			if (followedByMaxPool) {
				maxPool->CalculateLatency(1e20, maxPool->capLoad, numOutputperTile);
				maxPool->CalculatePower(numOutputperTile);
				if (!param->sync_data_transfer) {
				*readLatency += maxPool->readLatency;
				*coreLatencyOther += maxPool->readLatency;
				}
				*readDynamicEnergy += maxPool->readDynamicEnergy;
				*coreEnergyOther += maxPool->readDynamicEnergy;
			}
		}
	}

	if (!param->pipeline) {
		if (param->globalBusType) {
			GhTree->CalculateLatency(0,0,numTileEachLayer[0][l],numTileEachLayer[1][l], NMTileheight, NMTilewidth, numInVector);
			GhTree->CalculatePower(0,0,numTileEachLayer[0][l],numTileEachLayer[1][l], NMTileheight, NMTilewidth, numInVector*param->numBitInput, numInVector);
		} else {
			/* 与上方 includePostOps 分支一致：假设本层 tile 在 2D 上尽量均匀排布，
			 * 用接近平方的网格估算 X/Y 方向的总线长度和读写次数。
			 */
			int tileCountLayer = (int)(numTileEachLayer[0][l] * numTileEachLayer[1][l]);
			if (tileCountLayer < 1) {
				tileCountLayer = 1;
			}
			int busRows = (int)ceil(sqrt((double)tileCountLayer));
			int busCols = (int)ceil((double)tileCountLayer / (double)busRows);

			int x_end = busCols - 1;
			int y_init = 0;

			double unitHeightBus = max(CMTileheight, NMTileheight);
			double unitWidthBus  = max(CMTilewidth,  NMTilewidth);

			double numOutput = numInVector * netStructure[l][5];
			double numOutputperTile = ceil(numOutput / (numTileEachLayer[0][l]*numTileEachLayer[1][l]));
			double bitsPerOutput = param->numBitInput;
			double numBitInputTotal  = numOutputperTile * bitsPerOutput;
			double numReadInput      = numBitInputTotal / GBus->busWidth;
			double numBitOutputTotal = numBitInputTotal;
			double numReadOutput     = numBitOutputTotal / GBus->busWidth;
			double numBitInput  = numBitInputTotal;
			double numBitOutput = numBitOutputTotal;

			GBus->CalculateLatency(x_end, y_init, unitHeightBus, unitWidthBus, numReadInput, numReadOutput);
			GBus->CalculatePower(x_end, y_init, unitHeightBus, unitWidthBus, numBitInput, numBitOutput);
		}

		*bufferLatency += globalBuffer->readLatency + globalBuffer->writeLatency;
		*icLatency += GhTree->readLatency + GBus->readLatency;
		*readLatency += globalBuffer->readLatency + globalBuffer->writeLatency + GhTree->readLatency + GBus->readLatency;
		*coreLatencyOther += globalBuffer->readLatency + globalBuffer->writeLatency + GhTree->readLatency + GBus->readLatency;

		*bufferDynamicEnergy += globalBuffer->readDynamicEnergy + globalBuffer->writeDynamicEnergy;
		*icDynamicEnergy += GhTree->readDynamicEnergy + GBus->readDynamicEnergy;
		*readDynamicEnergy += globalBuffer->readDynamicEnergy + globalBuffer->writeDynamicEnergy + GhTree->readDynamicEnergy + GBus->readDynamicEnergy;
		*coreEnergyOther += globalBuffer->readDynamicEnergy + globalBuffer->writeDynamicEnergy + GhTree->readDynamicEnergy + GBus->readDynamicEnergy;
	}

	*leakage = planeLeakage;
	*leakageSRAMInUse = planeLeakageSRAMInUse;

	param->numColPerSynapse = originalNumColPerSynapse;
	return 0;
}

vector<double> TileDesignCM(double tileSize, const vector<int > &markNM, const vector<vector<double> > &netStructure, int numRowPerSynapse, int numColPerSynapse) {
	double numTileTotal = 0;
	double matrixTotalCM = 0;
	double utilization = 0;
	for (int i=0; i<netStructure.size(); i++) {
		double effectiveOut = GetEffectiveOutCols(netStructure, i);
		if (effectiveOut <= 0) {
			continue;
		}
		if (markNM[i] == 0) {
			numTileTotal += ceil((double) netStructure[i][2]*(double) netStructure[i][3]*(double) netStructure[i][4]*(double) numRowPerSynapse/(double) tileSize) * ceil(effectiveOut*numColPerSynapse/tileSize);
			matrixTotalCM += netStructure[i][2]*netStructure[i][3]*netStructure[i][4]*numRowPerSynapse*effectiveOut*numColPerSynapse;
		}
	}
	utilization = matrixTotalCM/(numTileTotal*tileSize*tileSize);
	
	vector<double> tileDesignCM;
	tileDesignCM.push_back(numTileTotal);
	tileDesignCM.push_back(matrixTotalCM);
	tileDesignCM.push_back(utilization);
	return tileDesignCM;
	tileDesignCM.clear();
}

vector<double> TileDesignNM(double peSize, const vector<int > &markNM, const vector<vector<double> > &netStructure, int numRowPerSynapse, int numColPerSynapse, double numPENM){
	double numTileTotal = 0;
	double matrixTotalNM = 0;
	double utilization = 0;
	for (int i=0; i<netStructure.size(); i++) {
		double effectiveOut = GetEffectiveOutCols(netStructure, i);
		if (effectiveOut <= 0) {
			continue;
		}
		if (markNM[i] == 1) {
			numTileTotal += ceil((double) netStructure[i][2]*(double) numRowPerSynapse/(double) peSize) * ceil((double) effectiveOut*(double) numColPerSynapse/(double) peSize);
			matrixTotalNM += netStructure[i][2]*netStructure[i][3]*netStructure[i][4]*numRowPerSynapse*effectiveOut*numColPerSynapse;
		}
	}
	utilization = matrixTotalNM/(numTileTotal*peSize*peSize*numPENM);
	vector<double> tileDesignNM;
	tileDesignNM.push_back(numTileTotal);
	tileDesignNM.push_back(matrixTotalNM);
	tileDesignNM.push_back(utilization);
	return tileDesignNM;
	tileDesignNM.clear();
}

vector<vector<double> > PEDesign(bool Design, double peSize, double desiredTileSize, double numTileTotal, const vector<int > &markNM, const vector<vector<double> > &netStructure, int numRowPerSynapse, int numColPerSynapse) {
	double matrixTotalCM = 0;
	double utilization = 0;
	vector<double> peDupRow;
	vector<double> peDupCol;
	for (int i=0; i<netStructure.size(); i++) {
		int actualDupRow = 0;
		int actualDupCol = 0;
		double effectiveOut = GetEffectiveOutCols(netStructure, i);
		if (effectiveOut <= 0) {
			peDupRow.push_back(0);
			peDupCol.push_back(0);
			continue;
		}
		if (markNM[i] ==0) {
			if ( (netStructure[i][2]*netStructure[i][3]*netStructure[i][4]*numRowPerSynapse <= desiredTileSize)||(effectiveOut*numColPerSynapse <= desiredTileSize) ) {
				int peForOneMatrixRow = ceil((double) netStructure[i][2]*(double) netStructure[i][3]*(double) netStructure[i][4]*(double) numRowPerSynapse/(double) peSize);
				int peForOneMatrixCol = ceil((double) effectiveOut*(double) numColPerSynapse/(double) peSize);
				int numPERow = ceil((double) desiredTileSize/(double) peSize);
				int numPECol = ceil((double) desiredTileSize/(double) peSize);
				actualDupRow = floor(numPERow/peForOneMatrixRow)==0? 1:floor(numPERow/peForOneMatrixRow);
				actualDupCol = floor(numPECol/peForOneMatrixCol)==0? 1:floor(numPECol/peForOneMatrixCol);
				matrixTotalCM += actualDupRow*actualDupCol*netStructure[i][2]*netStructure[i][3]*netStructure[i][4]*numRowPerSynapse*effectiveOut*numColPerSynapse;
			} else {
				actualDupRow = 1;
				actualDupCol = 1;
				matrixTotalCM += actualDupRow*actualDupCol*netStructure[i][2]*netStructure[i][3]*netStructure[i][4]*numRowPerSynapse*effectiveOut*numColPerSynapse;
			}
		} else {
			actualDupRow = 1;
			actualDupCol = 1;
		}
		peDupRow.push_back(actualDupRow);
		peDupCol.push_back(actualDupCol);
	}
	utilization = matrixTotalCM/(numTileTotal*desiredTileSize*desiredTileSize);
	
	vector<double> matrixTotal;
	matrixTotal.push_back(matrixTotalCM);
	vector<double> utiliz;
	utiliz.push_back(utilization);
	vector<vector<double> > peDesignCM;
	peDesignCM.push_back(matrixTotal);
	peDesignCM.push_back(utiliz);
	matrixTotal.clear();
	utiliz.clear();
	
	vector<vector<double> > peDup;
	peDup.push_back(peDupRow);
	peDup.push_back(peDupCol);
	peDupRow.clear();
	peDupCol.clear();
	if (Design) {
		return peDesignCM;
	} else {
		return peDup;
	}
	peDesignCM.clear();
	peDup.clear();
}

vector<vector<double> > SubArrayDup(double desiredPESizeCM, double desiredPESizeNM, const vector<int > &markNM, const vector<vector<double> > &netStructure, int numRowPerSynapse, int numColPerSynapse) {
	vector<double> subArrayDupRow;
	vector<double> subArrayDupCol;
	
	for (int i=0; i<netStructure.size(); i++) {
		int actualDupRow = 0;
		int actualDupCol = 0;
		double effectiveOut = GetEffectiveOutCols(netStructure, i);
		if (effectiveOut <= 0) {
			subArrayDupRow.push_back(0);
			subArrayDupCol.push_back(0);
			continue;
		}
		if (markNM[i] == 0){
			if ( (netStructure[i][2]*netStructure[i][3]*netStructure[i][4]*numRowPerSynapse <= desiredPESizeCM)||(effectiveOut*numColPerSynapse <= desiredPESizeCM) ) {
				int arrayForOneMatrixRow = ceil((double) netStructure[i][2]*(double) netStructure[i][3]*(double) netStructure[i][4]*(double) numRowPerSynapse/(double) param->numRowSubArray);
				int arrayForOneMatrixCol = ceil((double) effectiveOut*(double) numColPerSynapse/(double) param->numColSubArray);
				int numSubArrayRow = ceil((double) desiredPESizeCM/(double) param->numRowSubArray);
				int numSubArrayCol = ceil((double) desiredPESizeCM/(double) param->numColSubArray);
				actualDupRow = floor(numSubArrayRow/arrayForOneMatrixRow)==0? 1:floor(numSubArrayRow/arrayForOneMatrixRow);
				actualDupCol = floor(numSubArrayCol/arrayForOneMatrixCol)==0? 1:floor(numSubArrayCol/arrayForOneMatrixCol);
			} else {
				actualDupRow = 1;
				actualDupCol = 1;
			}
		} else {
			if ( (netStructure[i][2]*numRowPerSynapse <= desiredPESizeNM)||(effectiveOut*numColPerSynapse <= desiredPESizeNM) ) {
				int arrayForOneMatrixRow = ceil((double) netStructure[i][2]*(double) numRowPerSynapse/(double) param->numRowSubArray);
				int arrayForOneMatrixCol = ceil((double) effectiveOut*(double) numColPerSynapse/(double) param->numColSubArray);
				int numSubArrayRow = ceil((double) desiredPESizeNM/(double) param->numRowSubArray);
				int numSubArrayCol = ceil((double) desiredPESizeNM/(double) param->numColSubArray);
				actualDupRow = floor(numSubArrayRow/arrayForOneMatrixRow)==0? 1:floor(numSubArrayRow/arrayForOneMatrixRow);
				actualDupCol = floor(numSubArrayCol/arrayForOneMatrixCol)==0? 1:floor(numSubArrayCol/arrayForOneMatrixCol);
			} else {
				actualDupRow = 1;
				actualDupCol = 1;
			}
		}
		subArrayDupRow.push_back(actualDupRow);
		subArrayDupCol.push_back(actualDupCol);
	}
	vector<vector<double> > subArrayDup;
	subArrayDup.push_back(subArrayDupRow);
	subArrayDup.push_back(subArrayDupCol);
	subArrayDupRow.clear();
	subArrayDupCol.clear();
	return subArrayDup;
	subArrayDup.clear();
}

vector<vector<double> > OverallEachLayer(bool utilization, bool speedUp, const vector<vector<double> > &peDup, const vector<vector<double> > &subArrayDup, const vector<int> &pipelineSpeedUp, double desiredTileSizeCM, 
										double desiredPESizeNM, const vector<int > &markNM, const vector<vector<double> > &netStructure, int numRowPerSynapse, int numColPerSynapse, double numPENM) {
	vector<double> numTileEachLayerRow;
	vector<double> numTileEachLayerCol;
	vector<vector<double> > utilizationEachLayer;	
	vector<double> speedUpEachLayerRow;
	vector<double> speedUpEachLayerCol;
	
	for (int i=0; i<netStructure.size(); i++) {
		vector<double> utilization;
		double numtileEachLayerRow, numtileEachLayerCol, utilizationEach;
		double effectiveOut = GetEffectiveOutCols(netStructure, i);
		if (effectiveOut <= 0) {
			numTileEachLayerRow.push_back(0);
			numTileEachLayerCol.push_back(0);
			utilization.push_back(0);
			utilizationEachLayer.push_back(utilization);
			speedUpEachLayerRow.push_back(0);
			speedUpEachLayerCol.push_back(0);
			utilization.clear();
			continue;
		}
		if (markNM[i] == 0) {
			// conventional mapping
			if (!param->pipeline) {
				// layer-by-layer process
				numtileEachLayerRow = ceil((double) netStructure[i][2]*(double) netStructure[i][3]*(double) netStructure[i][4]*(double) numRowPerSynapse/desiredTileSizeCM);
				numtileEachLayerCol = ceil((double) effectiveOut*(double) numColPerSynapse/(double) desiredTileSizeCM);
				utilizationEach = (peDup[0][i]*peDup[1][i]*subArrayDup[0][i]*subArrayDup[1][i]*netStructure[i][2]*netStructure[i][3]*netStructure[i][4]
											*numRowPerSynapse*effectiveOut*numColPerSynapse)/(numtileEachLayerRow*numtileEachLayerCol*desiredTileSizeCM*desiredTileSizeCM);

				utilization.push_back(utilizationEach);
			} else {
				// pipeline system
				// original design
				numtileEachLayerRow = ceil((double) netStructure[i][2]*(double) netStructure[i][3]*(double) netStructure[i][4]*(double) numRowPerSynapse/desiredTileSizeCM)
										*ceil(pipelineSpeedUp[i]/(peDup[0][i]*peDup[1][i]*subArrayDup[0][i]*subArrayDup[1][i]));
				numtileEachLayerCol = ceil((double) effectiveOut*(double) numColPerSynapse/(double) desiredTileSizeCM);

				utilizationEach = (MAX(pipelineSpeedUp[i], peDup[0][i]*peDup[1][i]*subArrayDup[0][i]*subArrayDup[1][i])*netStructure[i][2]*netStructure[i][3]*netStructure[i][4]
									*numRowPerSynapse*effectiveOut*numColPerSynapse)/(numtileEachLayerRow*numtileEachLayerCol*desiredTileSizeCM*desiredTileSizeCM);

				utilization.push_back(utilizationEach);
			}
		} else {
			if (!param->pipeline) {
				// novel mapping
				numtileEachLayerRow = ceil((double) netStructure[i][2]*(double) numRowPerSynapse/(double) desiredPESizeNM);
				numtileEachLayerCol = ceil((double) effectiveOut*(double) numColPerSynapse/(double) desiredPESizeNM);
				utilizationEach = (peDup[0][i]*peDup[1][i]*subArrayDup[0][i]*subArrayDup[1][i]*netStructure[i][2]*numPENM*numRowPerSynapse*effectiveOut
											*numColPerSynapse)/(numtileEachLayerRow*numtileEachLayerCol*desiredPESizeNM*desiredPESizeNM*numPENM);
				
				utilization.push_back(utilizationEach);
			} else {
				// novel mapping
				numtileEachLayerRow = ceil((double) netStructure[i][2]*(double) numRowPerSynapse/(double) desiredPESizeNM)
										*ceil(pipelineSpeedUp[i]/(peDup[0][i]*peDup[1][i]*subArrayDup[0][i]*subArrayDup[1][i]));
				numtileEachLayerCol = ceil((double) effectiveOut*(double) numColPerSynapse/(double) desiredPESizeNM);
				utilizationEach = (MAX(pipelineSpeedUp[i], peDup[0][i]*peDup[1][i]*subArrayDup[0][i]*subArrayDup[1][i])*netStructure[i][2]*numPENM*numRowPerSynapse*effectiveOut
											*numColPerSynapse)/(numtileEachLayerRow*numtileEachLayerCol*desiredPESizeNM*desiredPESizeNM*numPENM);
				
				utilization.push_back(utilizationEach);
			}
		}
		numTileEachLayerRow.push_back(numtileEachLayerRow);
		numTileEachLayerCol.push_back(numtileEachLayerCol);
		utilizationEachLayer.push_back(utilization);
		if (!param->pipeline) {
			speedUpEachLayerRow.push_back(peDup[0][i]*subArrayDup[0][i]);
			speedUpEachLayerCol.push_back(peDup[1][i]*subArrayDup[1][i]);
		} else {
			speedUpEachLayerRow.push_back(peDup[0][i]*subArrayDup[0][i]*ceil(pipelineSpeedUp[i]/(peDup[0][i]*peDup[1][i]*subArrayDup[0][i]*subArrayDup[1][i])));
			speedUpEachLayerCol.push_back(peDup[1][i]*subArrayDup[1][i]);
		}
		utilization.clear();
	}

	vector<vector<double> > numTileEachLayer;
	numTileEachLayer.push_back(numTileEachLayerRow);
	numTileEachLayer.push_back(numTileEachLayerCol);
	numTileEachLayerRow.clear();
	numTileEachLayerCol.clear();
	
	vector<vector<double> > speedUpEachLayer;
	speedUpEachLayer.push_back(speedUpEachLayerRow);
	speedUpEachLayer.push_back(speedUpEachLayerCol);
	speedUpEachLayerRow.clear();
	speedUpEachLayerCol.clear();

	if (utilization) {
		return utilizationEachLayer;
	} else if (speedUp) {
		return speedUpEachLayer;
	} else {
		return numTileEachLayer;
	}
	utilizationEachLayer.clear();
	speedUpEachLayer.clear();
	numTileEachLayer.clear();
}



vector<vector<double> > LoadInWeightData(const string &weightfile, int numRowPerSynapse, int numColPerSynapse, double maxConductance, double minConductance) {
	
	ifstream fileone(weightfile.c_str());                           
	string lineone;
	string valone;
	
	int ROW = 0;
	int COL = 0;
	
	if (!fileone.good()) {                                       
		cerr << "Error: the fileone cannot be opened!" << endl;
		exit(1);
	}else{
		while (getline(fileone, lineone, '\n')) {                   
			ROW++;                                             
		}
		fileone.clear();
		fileone.seekg(0, ios::beg);                               
		if (getline(fileone, lineone, '\n')) {                      
			istringstream iss (lineone);                         
			while (getline(iss, valone, ',')) {                   
				COL++;
			}
		}	
	}
	fileone.clear();
	fileone.seekg(0, ios::beg);                   
	
	
	double NormalizedMin = 0;
	double NormalizedMax = pow(2, param->synapseBit);
	
	double RealMax = param->algoWeightMax;
	double RealMin = param->algoWeightMin;
	
	vector<vector<double> > weight;            
	// load the data into a weight matrix ...
	for (int row=0; row<ROW; row++) {	
		vector<double> weightrow;
		vector<double> weightrowb;
		getline(fileone, lineone, '\n');              
		istringstream iss;
		iss.str(lineone);
		for (int col=0; col<COL; col++) {       
			while(getline(iss, valone, ',')){	
				istringstream fs;
				fs.str(valone);
				double f=0;
				fs >> f;	
				//normalize weight to integer
				double newdata = ((NormalizedMax-NormalizedMin)/(RealMax-RealMin)*(f-RealMax)+NormalizedMax);
				if (newdata >= 0) {
					newdata += 0.5;
				}else {
					newdata -= 0.5;
				}
				// map and expend the weight in memory array
				int cellrange = pow(2, param->cellBit);
				vector<double> synapsevector(numColPerSynapse);       
				int value = newdata; 
				
				if (param->BNNparallelMode) {
					if (value == 1) {
						weightrow.push_back(maxConductance);
						weightrow.push_back(minConductance);
					} else {
						weightrow.push_back(minConductance);
						weightrow.push_back(maxConductance);
					}
				} else if (param->XNORparallelMode || param->XNORsequentialMode) {
					if (value == 1) {
						weightrow.push_back(maxConductance);
						weightrowb.push_back(minConductance);
					} else {
						weightrow.push_back(minConductance);
						weightrowb.push_back(maxConductance);
					}
				} else {
					int remainder;   
					for (int z=0; z<numColPerSynapse; z++) {   
						remainder = ceil((double)(value%cellrange));
						value = ceil((double)(value/cellrange));
						synapsevector.insert(synapsevector.begin(), remainder);
					}
					for (int u=0; u<numColPerSynapse; u++) {
						double cellvalue = synapsevector[u];
						double conductance = cellvalue/(cellrange-1) * (maxConductance-minConductance) + minConductance;
						weightrow.push_back(conductance);
					}
				}
			}
		}
		if (param->XNORparallelMode || param->XNORsequentialMode) {
			weight.push_back(weightrow);
			weightrow.clear();
			weight.push_back(weightrowb);
			weightrowb.clear();
		} else {
			weight.push_back(weightrow);
			weightrow.clear();
		}
	}
	fileone.close();
	
	return weight;
	weight.clear();
}

vector<vector<double> > LoadInWeightPlaneData(const string &weightfile, int planeIndex, int numRowPerSynapse, double maxConductance, double minConductance) {
	ifstream fileone(weightfile.c_str());
	string lineone;
	string valone;

	int ROW = 0;
	int COL = 0;

	if (!fileone.good()) {
		cerr << "Error: the fileone cannot be opened!" << endl;
		exit(1);
	} else {
		while (getline(fileone, lineone, '\n')) {
			ROW++;
		}
		fileone.clear();
		fileone.seekg(0, ios::beg);
		if (getline(fileone, lineone, '\n')) {
			istringstream iss(lineone);
			while (getline(iss, valone, ',')) {
				COL++;
			}
		}
	}
	fileone.clear();
	fileone.seekg(0, ios::beg);

	double NormalizedMin = 0;
	double NormalizedMax = pow(2, param->synapseBit);
	double RealMax = param->algoWeightMax;
	double RealMin = param->algoWeightMin;

	vector<vector<double> > weight;
	for (int row = 0; row < ROW; row++) {
		vector<double> weightrow;
		getline(fileone, lineone, '\n');
		istringstream iss;
		iss.str(lineone);
		for (int col = 0; col < COL; col++) {
			while (getline(iss, valone, ',')) {
				istringstream fs;
				fs.str(valone);
				double f = 0;
				fs >> f;
				double newdata = ((NormalizedMax - NormalizedMin) / (RealMax - RealMin) * (f - RealMax) + NormalizedMax);
				if (newdata >= 0) {
					newdata += 0.5;
				} else {
					newdata -= 0.5;
				}
				int value = (int)newdata;
				int bit = (value >> planeIndex) & 1;
				weightrow.push_back(bit ? maxConductance : minConductance);
			}
		}
		weight.push_back(weightrow);
	}
	fileone.close();

	return weight;
	weight.clear();
}



vector<vector<double> > CopyArray(const vector<vector<double> > &orginal, int positionRow, int positionCol, int numRow, int numCol) {
	
	vector<vector<double> > copy;
	for (int i=0; i<numRow; i++) {
		vector<double> copyRow;
		for (int j=0; j<numCol; j++) {
			copyRow.push_back(orginal[positionRow+i][positionCol+j]);
		}
		copy.push_back(copyRow);
		copyRow.clear();
	}
	
	return copy;
	copy.clear();
} 



vector<vector<double> > ReshapeArray(const vector<vector<double> > &orginal, int positionRow, int positionCol, int numRow, int numCol, int numPE, int weightMatrixRow) {
	
	vector<vector<double> > copy;

	for (int k=0; k<numPE; k++) {
		for (int i=0; i<numRow; i++) {
			vector<double> copyRow;
			for (int j=0; j<numCol; j++) {
				copyRow.push_back(orginal[positionRow+k*weightMatrixRow+i][positionCol+j]);
			}
			copy.push_back(copyRow);
			copyRow.clear();
		}
	}
	
	return copy;
	copy.clear();
} 



vector<vector<double> > LoadInInputData(const string &inputfile) {
	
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

	vector<vector<double> > inputvector;              
	// load the data into inputvector ...
	for (int row=0; row<ROWin; row++) {	
		vector<double> inputvectorrow;
		vector<double> inputvectorrowb;
		getline(infile, inputline, '\n');             
		istringstream iss;
		iss.str(inputline);
		for (int col=0; col<COLin; col++) {
			while(getline(iss, inputval, ',')){	
				istringstream fs;
				fs.str(inputval);
				int val=0;
				fs >> val;
				int f=0;

				//1.5 update: inputs are stored as integers now, need to convert to binary
				for (int i = 0; i < param->numBitInput; i++) {
					f = (val >> (param->numBitInput - 1 - i)) & 1;

					if (param->BNNparallelMode) {
						if (f == 1) {
							inputvectorrow.push_back(1);
						} else {
							inputvectorrow.push_back(0);
						}
					} else if (param->XNORparallelMode || param->XNORsequentialMode) {
						if (f == 1) {
							inputvectorrow.push_back(1);
							inputvectorrowb.push_back(0);
						} else {
							inputvectorrow.push_back(0);
							inputvectorrowb.push_back(1);
						}
					} else {
						inputvectorrow.push_back(f);
					}
				}
			}
		}
		if (param->XNORparallelMode || param->XNORsequentialMode) {
			inputvector.push_back(inputvectorrow);
			inputvectorrow.clear();
			inputvector.push_back(inputvectorrowb);
			inputvectorrowb.clear();
		} else {
			inputvector.push_back(inputvectorrow);
			inputvectorrow.clear();
		}
	}
	// close the input file ...
	infile.close();
	
	return inputvector;
	inputvector.clear();
}




vector<vector<double> > CopyInput(const vector<vector<double> > &orginal, int positionRow, int numInputVector, int numRow) {
	
	vector<vector<double> > copy;
	for (int i=0; i<numRow; i++) {
		vector<double> copyRow;
		for (int j=0; j<numInputVector; j++) {
			copyRow.push_back(orginal[positionRow+i][j]);
		}
		copy.push_back(copyRow);
		copyRow.clear();
	}
	
	return copy;
	copy.clear();
	
} 



vector<vector<double> > ReshapeInput(const vector<vector<double> > &orginal, int positionRow, int numInputVector, int numRow, int numPE, int weightMatrixRow) {
	
	vector<vector<double> > copy;

	for (int k=0; k<numPE; k++) {
		for (int i=0; i<numRow; i++) {
			vector<double> copyRow;
			for (int j=0; j<numInputVector; j++) {
				copyRow.push_back(orginal[positionRow+k*weightMatrixRow+i][j]);
			}
			copy.push_back(copyRow);
			copyRow.clear();
		}
	}
	
	return copy;
	copy.clear();
} 
