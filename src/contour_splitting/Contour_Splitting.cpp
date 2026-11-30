// Memory-optimized version preserving exact results of the original code.

#include <vtkAbstractCellLocator.h>
#include <vtkConnectivityFilter.h>
#include <vtkContourFilter.h>
#include <vtkCellArray.h>
#include <vtkCellCenters.h>
#include <vtkCellData.h>
#include <vtkDataArray.h>
#include <vtkDataSet.h>
#include <vtkDataSetTriangleFilter.h>
#include <vtkDataSetReader.h>
#include <vtkDataSetWriter.h>
#include <vtkFloatArray.h>
#include <vtkGenericCell.h>
#include <vtkIdList.h>
#include <vtkIntArray.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPointInterpolator.h>
#include <vtkPoints.h>
#include <vtkSmartPointer.h>
#include <vtkStaticPointLocator.h>
#include <vtkThreshold.h>
#include <vtkUnstructuredGrid.h>
#include <vtkVoronoiKernel.h>

#include <ttkMergeTree.h>
#include <ttkManifoldCheck.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

std::ofstream logFile;

void getDisconnectedRegions(vtkDataSet* dataset, int& numRegions) {
	vtkNew<vtkConnectivityFilter> connFilter;
	connFilter->SetInputData(dataset);
	connFilter->SetRegionIdAssignmentMode(vtkConnectivityFilter::CELL_COUNT_DESCENDING);
	connFilter->SetExtractionModeToAllRegions();
	connFilter->ColorRegionsOn();
	connFilter->Update();

	vtkNew<vtkIntArray> RegionIdArr;
	RegionIdArr->DeepCopy(connFilter->GetOutput()->GetCellData()->GetArray("RegionId"));
	numRegions = connFilter->GetNumberOfExtractedRegions();

	connFilter->GetOutput()->ReleaseData();
	dataset->GetCellData()->AddArray(RegionIdArr);
}

void performManifoldCheck(vtkDataSet* dataset) {
	vtkNew<ttkManifoldCheck> manCheck;
	manCheck->SetInputData(dataset);
	manCheck->Update();

	vtkNew<vtkIntArray> VertexLinkComponentNumberArr;
	VertexLinkComponentNumberArr->DeepCopy(
		manCheck->GetOutput()->GetCellData()->GetArray("VertexLinkComponentNumber"));

	manCheck->GetOutput()->ReleaseData();
	dataset->GetCellData()->AddArray(VertexLinkComponentNumberArr);
}

void performThreshold(vtkDataSet* dataset, const std::string& arrayName) {
	vtkNew<vtkThreshold> manThreshold;
	manThreshold->SetInputData(dataset);
	manThreshold->SetInputArrayToProcess(0, 0, 0,
		vtkDataObject::FIELD_ASSOCIATION_CELLS, arrayName.c_str());
	manThreshold->SetLowerThreshold(1);
	manThreshold->SetUpperThreshold(1);
	manThreshold->Update();

	manThreshold->GetOutput()->GetCellData()->RemoveArray(arrayName.c_str());
	dataset->DeepCopy(manThreshold->GetOutput());
	manThreshold->GetOutput()->ReleaseData();
}

void getImmediateNeighborsFace(vtkDataSet* dataset, vtkIdType id, vtkIdList* neighborCells,
	vtkIdList* neighborCellIds, vtkIdList* pointCells)
{
	neighborCells->Reset();
	vtkCell* cell = dataset->GetCell(id);
	int numFaces = cell->GetNumberOfFaces();
	for (int faceId = 0; faceId < numFaces; faceId++)
	{
		pointCells->Reset();
		neighborCellIds->Reset();
		vtkCell* face = cell->GetFace(faceId);
		vtkIdList* facePoints = face->GetPointIds();
		for (int ptId = 0; ptId < facePoints->GetNumberOfIds(); ptId++)
		{
			pointCells->InsertNextId(facePoints->GetId(ptId));
		}
		dataset->GetCellNeighbors(id, pointCells, neighborCellIds);
		for (int j = 0; j < neighborCellIds->GetNumberOfIds(); j++)
		{
			neighborCells->InsertNextId(neighborCellIds->GetId(j));
		}
	}
	neighborCells->Sort();
}

void assignSegmentationCellIds(vtkDataSet* dataset)
{
	vtkNew<vtkIdList> cellPointIds;
	std::vector<std::pair<int, int>> cellPtsSegIds;
	vtkDataArray* SegmentationIds = dataset->GetPointData()->GetArray("SegmentationId");
	vtkIdType numCells = dataset->GetNumberOfCells();

	vtkNew<vtkIntArray> cellSegmentationIds;
	cellSegmentationIds->SetName("SegmentationCellId");
	cellSegmentationIds->SetNumberOfComponents(1);
	cellSegmentationIds->SetNumberOfTuples(numCells);

	for (vtkIdType i = 0; i < numCells; i++)
	{
		cellPtsSegIds.clear();
		dataset->GetCellPoints(i, cellPointIds);
		for (vtkIdType j = 0; j < cellPointIds->GetNumberOfIds(); j++)
		{
			vtkIdType ptId = cellPointIds->GetId(j);
			int segId = static_cast<int>(SegmentationIds->GetTuple1(ptId));
			bool found = false;
			for (auto& pair : cellPtsSegIds)
			{
				if (pair.first == segId)
				{
					pair.second++;
					found = true;
					break;
				}
			}
			if (!found)
			{
				cellPtsSegIds.emplace_back(segId, 1);
			}
		}

		int maxSegId = -1, maxSegCount = -1;
		for (const auto& pair : cellPtsSegIds)
		{
			if (pair.second > maxSegCount)
			{
				maxSegId = pair.first;
				maxSegCount = pair.second;
			}
		}

		cellSegmentationIds->SetTuple1(i, maxSegId);
	}
	cellSegmentationIds->Modified();
	dataset->GetCellData()->AddArray(cellSegmentationIds);
	dataset->GetPointData()->RemoveArray(SegmentationIds->GetName());
}

void getContourTree(vtkDataSet* dataset, vtkDataSet* treeArcs, vtkDataSet* treeNodes,
	const std::string& scalarName)
{
	vtkNew<ttkMergeTree> contourTree;
	contourTree->SetInputData(dataset);
	contourTree->SetTreeType(0);
	contourTree->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_POINTS, scalarName.c_str());
	contourTree->Update();

	vtkNew<vtkIntArray> SegmentationIdArr;
	SegmentationIdArr->DeepCopy(contourTree->GetOutput(2)->GetPointData()->GetArray("SegmentationId"));
	dataset->GetPointData()->AddArray(SegmentationIdArr);

	treeArcs->DeepCopy(contourTree->GetOutput(1));
	treeNodes->DeepCopy(contourTree->GetOutput(0));

	contourTree->GetOutput(0)->ReleaseData();
	contourTree->GetOutput(1)->ReleaseData();
	contourTree->GetOutput(2)->ReleaseData();
}

void getRegSegmentation(vtkDataSet* dataset, std::unordered_set<int>& seedRegionIds, const std::string& scalarName)
{
	vtkNew<vtkUnstructuredGrid> treeArcs;
	vtkNew<vtkUnstructuredGrid> treeNodes;
	getContourTree(dataset, treeArcs, treeNodes, scalarName);

	vtkDataArray* segIdArray = treeArcs->GetCellData()->GetArray("SegmentationId");
	vtkDataArray* downNodeIdArray = treeArcs->GetCellData()->GetArray("downNodeId");
	vtkDataArray* upNodeIdArray = treeArcs->GetCellData()->GetArray("upNodeId");
	vtkDataArray* criticalTypeArray = treeNodes->GetPointData()->GetArray("CriticalType");

	for (vtkIdType cellId = 0; cellId < treeArcs->GetNumberOfCells(); cellId++)
	{
		int downNodeid = static_cast<int>(downNodeIdArray->GetTuple1(cellId));
		int upNodeid = static_cast<int>(upNodeIdArray->GetTuple1(cellId));
		if (criticalTypeArray->GetTuple1(downNodeid) == 0 && criticalTypeArray->GetTuple1(upNodeid) == 1)
		{
			int segId = static_cast<int>(segIdArray->GetTuple1(cellId));
			seedRegionIds.insert(segId);
		}
	}

	treeArcs->Initialize();
	treeNodes->Initialize();

	assignSegmentationCellIds(dataset);
}

void layering(vtkDataSet* dataset, const std::unordered_set<int>& seedRegionIds)
{
	vtkDataArray* segmentationCellIdArr = dataset->GetCellData()->GetArray("SegmentationCellId");
	vtkIdType numCells = dataset->GetNumberOfCells();

	vtkNew<vtkIdList> pointCells, neighborCellIds, scratchPointCells;
	std::unordered_map<int, int> cellPtsSegIds;
	std::vector<std::pair<vtkIdType, int>> changedColorIds;

	while (true)
	{
		changedColorIds.clear();

		for (vtkIdType i = 0; i < numCells; i++)
		{
			if (seedRegionIds.count(static_cast<int>(segmentationCellIdArr->GetTuple1(i))) >= 1)
			{
				continue;
			}
			cellPtsSegIds.clear();
			getImmediateNeighborsFace(dataset, i, pointCells, neighborCellIds, scratchPointCells);

			for (vtkIdType j = 0; j < pointCells->GetNumberOfIds(); j++)
			{
				vtkIdType cellId = pointCells->GetId(j);
				int colorId = static_cast<int>(segmentationCellIdArr->GetTuple1(cellId));
				if (seedRegionIds.count(colorId) >= 1)
				{
					cellPtsSegIds[colorId]++;
				}
			}

			int maxSegId = -1, maxSegCount = -1;
			for (const auto& pair : cellPtsSegIds)
			{
				if (pair.second > maxSegCount)
				{
					maxSegId = pair.first;
					maxSegCount = pair.second;
				}
			}

			if (maxSegCount == -1)
			{
				continue;
			}

			changedColorIds.emplace_back(i, maxSegId);
		}

		if (changedColorIds.empty())
		{
			break;
		}

		for (const auto& pair : changedColorIds)
		{
			segmentationCellIdArr->SetTuple1(pair.first, pair.second);
		}
	}

	segmentationCellIdArr->Modified();
}

void prepareManifoldTetraMesh(vtkUnstructuredGrid* tetMesh,
	std::vector<std::pair<int, std::vector<vtkIdType>>>& orderedRegions)
{
	vtkNew<vtkDataSetTriangleFilter> tetrahedralize;
	tetrahedralize->SetInputData(tetMesh);
	tetrahedralize->Update();
	tetMesh->DeepCopy(tetrahedralize->GetOutput());
	tetrahedralize->GetOutput()->ReleaseData();

	std::cout << "Checking manifold.." << std::endl;
	performManifoldCheck(tetMesh);
	performThreshold(tetMesh, "VertexLinkComponentNumber");

	int numRegions = 0;
	getDisconnectedRegions(tetMesh, numRegions);

	// Group cells in the exact same std::unordered_map insertion/bucket order as original REGIONS
	std::unordered_map<int, std::vector<vtkIdType>> regionMap;
	vtkDataArray* regColorIds = tetMesh->GetCellData()->GetArray("RegionId");
	vtkIdType numCells = tetMesh->GetNumberOfCells();
	for (vtkIdType cellId = 0; cellId < numCells; ++cellId) {
		int regionId = static_cast<int>(regColorIds->GetTuple1(cellId));
		regionMap[regionId].push_back(cellId);
	}

	// Reorder tetMesh cells into REGIONS iteration order so cell indices & locator tie-breaking
	// match vtkAppendDataSets from the original code 1-for-1 without duplicating geometry
	vtkNew<vtkCellArray> reorderedCells;
	vtkNew<vtkIdList> ptIds;
	orderedRegions.clear();
	orderedRegions.reserve(regionMap.size());

	vtkIdType runningCellOffset = 0;
	for (auto& pair : regionMap) {
		int regionId = pair.first;
		std::vector<vtkIdType>& origIds = pair.second;
		std::vector<vtkIdType> newIds;
		newIds.reserve(origIds.size());

		for (vtkIdType oldCellId : origIds) {
			tetMesh->GetCellPoints(oldCellId, ptIds);
			reorderedCells->InsertNextCell(ptIds);
			newIds.push_back(runningCellOffset++);
		}
		orderedRegions.emplace_back(regionId, std::move(newIds));
	}

	tetMesh->GetCellData()->RemoveArray("RegionId");
	tetMesh->SetCells(VTK_TETRA, reorderedCells);
}

void colorRegions(vtkUnstructuredGrid* tetMesh,
	const std::vector<std::pair<int, std::vector<vtkIdType>>>& orderedRegions,
	vtkDataSet* DATASET, const std::string& scalarName, const std::string& segArrayName)
{
	vtkIdType numTetCells = tetMesh->GetNumberOfCells();
	vtkIdType numOrigCells = DATASET->GetNumberOfCells();
	vtkDataArray* sourceScalarArr = tetMesh->GetPointData()->GetArray(scalarName.c_str());

	vtkNew<vtkIntArray> tetSegIds;
	tetSegIds->SetName(segArrayName.c_str());
	tetSegIds->SetNumberOfComponents(1);
	tetSegIds->SetNumberOfTuples(numTetCells);

	int MAX_ID = 0;
	int count = 0;
	vtkNew<vtkIdList> pointIds;

	for (const auto& pair : orderedRegions)
	{
		count++;
		const std::vector<vtkIdType>& cellIds = pair.second;

		// Build compact single-region grid (identical to original createRegionMappings, 1 region at a time)
		vtkNew<vtkUnstructuredGrid> regionDataset;
		vtkNew<vtkPoints> regionPoints;
		vtkNew<vtkCellArray> regionCells;

		// Preserve exact array type (float vs double) from sourceScalarArr
		auto regionScalar = vtkSmartPointer<vtkDataArray>::Take(sourceScalarArr->NewInstance());
		regionScalar->SetName(scalarName.c_str());
		regionScalar->SetNumberOfComponents(sourceScalarArr->GetNumberOfComponents());

		std::map<int, int> globalToLocalPointMap;
		std::vector<vtkIdType> localPtIds;

		for (vtkIdType tetCellId : cellIds) {
			tetMesh->GetCellPoints(tetCellId, pointIds);
			localPtIds.resize(pointIds->GetNumberOfIds());

			for (int j = 0; j < pointIds->GetNumberOfIds(); ++j) {
				int globalId = static_cast<int>(pointIds->GetId(j));
				auto it = globalToLocalPointMap.find(globalId);
				if (it == globalToLocalPointMap.end()) {
					int newId = static_cast<int>(regionPoints->InsertNextPoint(tetMesh->GetPoint(globalId)));
					regionScalar->InsertNextTuple(globalId, sourceScalarArr);
					it = globalToLocalPointMap.emplace(globalId, newId).first;
				}
				localPtIds[j] = it->second;
			}
			regionCells->InsertNextCell(static_cast<int>(localPtIds.size()), localPtIds.data());
		}

		regionDataset->SetPoints(regionPoints);
		regionDataset->SetCells(VTK_TETRA, regionCells);
		regionDataset->GetPointData()->AddArray(regionScalar);

		std::unordered_set<int> seedRegionIds;
		getRegSegmentation(regionDataset, seedRegionIds, scalarName);
		layering(regionDataset, seedRegionIds);

		vtkDataArray* segmentationCellIdArr = regionDataset->GetCellData()->GetArray("SegmentationCellId");

		int localMax = -1;
		for (vtkIdType localCellId = 0; localCellId < static_cast<vtkIdType>(cellIds.size()); ++localCellId)
		{
			int segId = static_cast<int>(segmentationCellIdArr->GetTuple1(localCellId));
			int globalSegId = segId + MAX_ID;
			if (globalSegId > localMax) {
				localMax = globalSegId;
			}
			tetSegIds->SetTuple1(cellIds[localCellId], globalSegId);
		}
		if (localMax >= MAX_ID) {
			MAX_ID = localMax + 1;
		}
		std::cout << count << " " << orderedRegions.size() << std::endl;
		// regionDataset and its buffers are released immediately at end of iteration
	}

	// Build exact same cell locator on tetMesh as original vtkAppendDataSets output
	vtkPointSet* PS = vtkPointSet::SafeDownCast(tetMesh);
	PS->BuildCellLocator();
	PS->EditableOff();
	vtkAbstractCellLocator* CellLocator = PS->GetCellLocator();

	vtkNew<vtkCellCenters> cellCenters;
	cellCenters->SetInputData(DATASET);
	cellCenters->Update();
	vtkDataSet* centers = cellCenters->GetOutput();

	vtkNew<vtkIntArray> regColorIds;
	regColorIds->SetNumberOfComponents(1);
	regColorIds->SetNumberOfTuples(numOrigCells);
	regColorIds->SetName(segArrayName.c_str());

	for (vtkIdType i = 0; i < numOrigCells; i++)
	{
		double pt[3];
		centers->GetPoint(i, pt);
		double closestPoint[3];
		vtkIdType cellId;
		int subId;
		double dist2;
		CellLocator->FindClosestPoint(pt, closestPoint, cellId, subId, dist2);
		int colorId = static_cast<int>(tetSegIds->GetTuple1(cellId));
		regColorIds->SetTuple1(i, colorId);
	}

	cellCenters->GetOutput()->ReleaseData();
	PS->SetCellLocator(nullptr);

	DATASET->GetCellData()->AddArray(regColorIds);
	DATASET->GetCellData()->SetActiveScalars(regColorIds->GetName());
}

int main(int argc, char* argv[])
{
	vtkObject::GlobalWarningDisplayOff();

	if (argc < 2)
	{
		std::cerr << "Please specify the input filename." << std::endl;
		exit(1);
	}

	std::string datafile = argv[1];

	vtkNew<vtkDataSetReader> dataReader;
	dataReader->SetFileName(datafile.c_str());
	dataReader->Update();

	vtkSmartPointer<vtkDataSet> DATASET = vtkSmartPointer<vtkDataSet>::Take(
		dataReader->GetOutput()->NewInstance());
	DATASET->DeepCopy(dataReader->GetOutput());
	dataReader->GetOutput()->ReleaseData();

	std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();

	// Minimal working copy holding only geometry + the two needed scalar arrays
	vtkNew<vtkUnstructuredGrid> dataset;
	vtkUnstructuredGrid* origUG = vtkUnstructuredGrid::SafeDownCast(DATASET);
	if (origUG) {
		dataset->CopyStructure(origUG);
	}
	else {
		dataset->DeepCopy(DATASET);
		for (int i = dataset->GetPointData()->GetNumberOfArrays() - 1; i >= 0; --i) {
			const char* name = dataset->GetPointData()->GetArrayName(i);
			if (std::strcmp(name, "lambda2") != 0 && std::strcmp(name, "vorticity_mag") != 0) {
				dataset->GetPointData()->RemoveArray(i);
			}
		}
		while (dataset->GetCellData()->GetNumberOfArrays() > 0) {
			dataset->GetCellData()->RemoveArray(0);
		}
	}

	if (vtkDataArray* l2 = DATASET->GetPointData()->GetArray("lambda2")) {
		dataset->GetPointData()->AddArray(l2);
	}
	if (vtkDataArray* vm = DATASET->GetPointData()->GetArray("vorticity_mag")) {
		dataset->GetPointData()->AddArray(vm);
	}

	std::vector<std::pair<int, std::vector<vtkIdType>>> orderedRegions;
	prepareManifoldTetraMesh(dataset, orderedRegions);

	std::string segArrayName = "RegionIds";
	std::string scalarName = "lambda2";
	colorRegions(dataset, orderedRegions, DATASET, scalarName, segArrayName);

	segArrayName = "SegmentIds";
	scalarName = "vorticity_mag";
	colorRegions(dataset, orderedRegions, DATASET, scalarName, segArrayName);

	// Free tetrahedral mesh & region index lists before contour extraction
	orderedRegions.clear();
	orderedRegions.shrink_to_fit();
	dataset->Initialize();

	vtkDataArray* scalarThresholds = DATASET->GetFieldData()->GetArray("ScalarThreshold");
	double isoValue = scalarThresholds->GetTuple(0)[1];
	if (isoValue > 0) {
		isoValue = scalarThresholds->GetTuple(0)[0];
	}

	vtkNew<vtkContourFilter> contourFilter;
	contourFilter->SetInputData(DATASET);
	contourFilter->SetInputArrayToProcess(0, 0, 0,
		vtkDataObject::FIELD_ASSOCIATION_POINTS, "lambda2");
	contourFilter->SetValue(0, isoValue);
	contourFilter->Update();
	vtkDataSet* isoSurfaces = contourFilter->GetOutput();

	while (isoSurfaces->GetPointData()->GetNumberOfArrays() != 0) {
		isoSurfaces->GetPointData()->RemoveArray(0);
	}
	while (isoSurfaces->GetCellData()->GetNumberOfArrays() != 0) {
		isoSurfaces->GetCellData()->RemoveArray(0);
	}

	vtkDataArray* colorIdsArray = DATASET->GetCellData()->GetArray(segArrayName.c_str());

	vtkNew<vtkIntArray> regColorIds;
	regColorIds->SetNumberOfComponents(1);
	regColorIds->SetNumberOfTuples(isoSurfaces->GetNumberOfCells());
	regColorIds->SetName("SurfaceRegionIds");

	vtkPointSet* PS = vtkPointSet::SafeDownCast(DATASET);
	PS->BuildCellLocator();
	PS->EditableOff();
	vtkAbstractCellLocator* CellLocator = PS->GetCellLocator();

	vtkNew<vtkCellCenters> surfaceCellCenters;
	surfaceCellCenters->SetInputData(isoSurfaces);
	surfaceCellCenters->Update();
	vtkDataSet* centers = surfaceCellCenters->GetOutput();

	vtkNew<vtkGenericCell> localCell;
	double pcoords[3];
	double weights[8];
	double tol = CellLocator->GetTolerance();

	for (vtkIdType i = 0; i < isoSurfaces->GetNumberOfCells(); i++)
	{
		double pt[3];
		centers->GetPoint(i, pt);
		vtkIdType cellId = CellLocator->FindCell(pt, tol, localCell, pcoords, weights);
		if (cellId == -1) {
			std::cout << i << " ";
			continue;
		}
		int colorId = static_cast<int>(colorIdsArray->GetTuple1(cellId));
		regColorIds->SetTuple1(i, colorId);
	}

	surfaceCellCenters->GetOutput()->ReleaseData();
	PS->SetCellLocator(nullptr);

	isoSurfaces->GetCellData()->AddArray(regColorIds);
	isoSurfaces->GetCellData()->SetActiveScalars(regColorIds->GetName());
	isoSurfaces->GetCellData()->RemoveArray(segArrayName.c_str());

	std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
	std::cout << "Time difference = " << std::chrono::duration_cast<std::chrono::seconds>(end - begin).count() << "[s]" << std::endl;
	logFile << "Time difference = " << std::chrono::duration_cast<std::chrono::seconds>(end - begin).count() << "[s]" << std::endl;

	std::string temp = argv[1];
	temp = temp.erase(temp.length() - 4);
	temp = temp + "_Split.vtk";

	vtkNew<vtkDataSetWriter> writer;
	writer->SetInputData(DATASET);
	writer->SetFileName(temp.c_str());
	writer->SetFileTypeToBinary();
	writer->Write();

	DATASET = nullptr;

	temp = argv[1];
	temp = temp.erase(temp.length() - 4);
	temp = temp + "_Split_Isosurfaces.vtk";

	writer->SetInputData(isoSurfaces);
	writer->SetFileName(temp.c_str());
	writer->SetFileTypeToBinary();
	writer->Write();

	return EXIT_SUCCESS;
}
