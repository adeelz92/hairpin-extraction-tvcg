#include <vtkActor.h>
#include <vtkAppendFilter.h>
#include <vtkAppendPolyData.h>
#include <vtkUnsignedCharArray.h>
#include <vtkCamera.h>
#include <vtkCellData.h>
#include <vtkCellCenters.h>
#include <vtkClosestPointStrategy.h>
#include <vtkCompositeInterpolatedVelocityField.h>
#include <vtkDataSetTriangleFilter.h>
#include <vtkHausdorffDistancePointSetFilter.h>
#include <vtkStaticCellLocator.h>
#include <vtkStaticPointLocator.h>
#include <vtkCellLocator.h>
#include <vtkContourFilter.h>
#include <vtkPointLocator.h>
#include <vtkCleanPolyData.h>
#include <vtkColorTransferFunction.h>
#include <vtkConnectivityFilter.h>
#include <vtkCubeAxesActor.h>
#include <vtkDataArray.h>
#include <vtkDataSet.h>
#include <vtkDataSetMapper.h>
#include <vtkDataSetReader.h>
#include <vtkDataSetWriter.h>
#include <vtkFillHolesFilter.h>
#include <vtkFloatArray.h>
#include <vtkGaussianKernel.h>
#include <vtkVoronoiKernel.h>
#include <vtkGeometryFilter.h>
#include <vtkInformation.h>
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkLine.h>
#include <vtkLookupTable.h>
#include <vtkMaskPoints.h>
#include <vtkNamedColors.h>
#include <vtkNew.h>
#include <vtkOutlineFilter.h>
#include <vtkPointData.h>
#include <vtkPolyData.h>
#include <vtkPolyDataConnectivityFilter.h>
#include <vtkPolyDataMapper.h>
#include <vtkPolyLine.h>
#include <vtkPointInterpolator.h>
#include <vtkProperty.h>
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkScalarBarActor.h>
#include <vtkSelectEnclosedPoints.h>
#include <vtkSmoothPolyDataFilter.h>
#include <vtkSMPTools.h>
#include <vtkSphereSource.h>
#include <vtkStreamTracer.h>
#include <vtkSTLWriter.h>
#include <vtkStripper.h>
#include <vtkTextProperty.h>
#include <vtkTriangleFilter.h>
#include <vtkThreshold.h>
#include <vtkThresholdPoints.h>
#include <vtkUnstructuredGrid.h>
#include <vtkExtractGeometry.h>
#include <vtkBox.h>

#include <ttkGeometrySmoother.h>
#include <ttkManifoldCheck.h>
#include <ttkScalarFieldSmoother.h>

#include <random>
#include <set>
#include <unordered_set>
#include <unordered_map>
#include <vector>
#include <queue>
#include <future>
#include <chrono>
#include <thread>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <vtkMinimalStandardRandomSequence.h>

std::ofstream logFile;
std::ofstream VortexInfoFile;
vtkSmartPointer<vtkDataSet> DATASET;
vtkSmartPointer<vtkDataSet> ISOSURFACES;
std::unordered_set<vtkIdType> procesdRegions;
std::unordered_set<vtkIdType> procesdHeads;
std::unordered_set<vtkIdType> visitedRegions;
std::unordered_set<std::string> regionStrings;

// Lightweight cell ID index maps (replaces full VTK object maps to save RAM)
std::unordered_map<vtkIdType, std::vector<vtkIdType>> regionCellIdsMap;
std::unordered_map<vtkIdType, std::vector<vtkIdType>> isosurfaceCellIdsMap;

vtkSmartPointer<vtkAbstractCellLocator> CellLocator;
vtkSmartPointer<vtkAbstractCellLocator> isosurfacesCellLocator;
vtkSmartPointer<vtkAbstractPointLocator> PointLocator;

double DATASET_LENGTH = 0.0;

float streamTracerTime = 0;
float findCandidatesTime = 0;
float skelExtractionTime = 0;
float surfaceExtractionTime = 0;
float postProcessingTime = 0;
float skelFindTime = 0;

float interpolatorTime = 0;
float cleanTime = 0;
float smoothFilterTime = 0;
float CONSISTENCY = 0.8;

//////////Extract Skeleton Functor/////////////
#define CGAL_EIGEN3_ENABLED
#include <CGAL/Simple_cartesian.h>
#include <CGAL/Polyhedron_3.h>
#include <CGAL/extract_mean_curvature_flow_skeleton.h>
#include <CGAL/boost/graph/split_graph_into_polylines.h>
#include <CGAL/Polygon_mesh_processing/IO/polygon_mesh_io.h>

typedef CGAL::Simple_cartesian<double>                        Kernel;
typedef CGAL::Polyhedron_3<Kernel>                            Polyhedron;
typedef boost::graph_traits<Polyhedron>::vertex_descriptor    vertex_descriptor;
typedef CGAL::Mean_curvature_flow_skeletonization<Polyhedron> Skeletonization;
typedef Skeletonization::Skeleton                             Skeleton;
typedef Skeleton::vertex_descriptor                           Skeleton_vertex;
typedef Skeleton::edge_descriptor                             Skeleton_edge;

float Quality_Speed_Tradeoff = 0.2;
float Medially_centered_speed_tradeoff = 0.1;

bool contract_with_timeout(Skeletonization& mcs, double timeout_seconds = 60.0) {
	std::atomic<bool> timeout_occurred{ false };

	std::future<void> future = std::async(std::launch::async, [&]() {
		mcs.contract_until_convergence();
		});

	auto start_time = std::chrono::steady_clock::now();

	while (future.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready) {
		auto elapsed = std::chrono::steady_clock::now() - start_time;
		if (std::chrono::duration<double>(elapsed).count() >= timeout_seconds) {
			std::cout << "Timeout! Stopping skeletonization.\n";
			mcs.set_max_iterations(1);
			timeout_occurred = true;
			break;
		}
	}

	future.wait();
	return !timeout_occurred;
}

void readSkelInfo(std::string& filename, vtkPolyData* skeleton)
{
	std::fstream fin;
	fin.open(filename.c_str(), std::ios::in);
	if (!fin.is_open()) throw std::runtime_error("Could not open file");

	vtkNew<vtkPoints> points;
	vtkNew<vtkCellArray> cells;
	std::string line;
	double val, numPts;
	vtkSmartPointer<vtkPolyLine> polyLine = nullptr;

	int ptIdx = -1;
	int linePtIdx = 0;
	while (std::getline(fin, line))
	{
		std::stringstream ss(line);
		std::vector<double> results;

		while (ss >> val) {
			results.push_back(val);
		}

		if (results.size() == 1)
		{
			linePtIdx = 0;
			numPts = results.at(0);
			if (polyLine != nullptr)
			{
				cells->InsertNextCell(polyLine);
			}
			polyLine = vtkSmartPointer<vtkPolyLine>::New();
			polyLine->GetPointIds()->SetNumberOfIds(static_cast<vtkIdType>(numPts));
		}

		if (results.size() > 1)
		{
			double pt[3] = { results.at(0), results.at(1), results.at(2) };
			bool found = false;
			int i;
			for (i = 0; i < points->GetNumberOfPoints(); i++)
			{
				double x[3];
				points->GetPoint(i, x);
				if (pt[0] == x[0] && pt[1] == x[1] && pt[2] == x[2])
				{
					found = true;
					break;
				}
			}
			if (!found)
			{
				ptIdx++;
				points->InsertNextPoint(pt);
				polyLine->GetPointIds()->SetId(linePtIdx, ptIdx);
				linePtIdx++;
			}
			else
			{
				polyLine->GetPointIds()->SetId(linePtIdx, i);
				linePtIdx++;
			}
		}
	}
	if (polyLine != nullptr) {
		cells->InsertNextCell(polyLine);
	}

	skeleton->SetPoints(points);
	skeleton->SetLines(cells);
	fin.close();
}

struct Display_polylines {
	const Skeleton& skeleton;
	std::ofstream& out;
	int polyline_size;
	std::stringstream sstr;
	Display_polylines(const Skeleton& skeleton, std::ofstream& out)
		: skeleton(skeleton), out(out), polyline_size(0)
	{
	}
	void start_new_polyline() {
		polyline_size = 0;
		sstr.str("");
		sstr.clear();
	}
	void add_node(Skeleton_vertex v) {
		++polyline_size;
		sstr << skeleton[v].point << "\n";
	}
	void end_polyline()
	{
		out << polyline_size << "\n" << sstr.str();
	}
};

void refineSkeleton(vtkPolyData* skeleton)
{
	int numCells = skeleton->GetNumberOfCells();
	for (int i = 0; i < numCells; i++)
	{
		vtkCell* polyLine = skeleton->GetCell(i);
		if (polyLine->GetCellType() == 0 || polyLine->GetCellType() == 1)
		{
			skeleton->DeleteCell(i);
		}
	}
	skeleton->RemoveDeletedCells();
}

bool getSkeleton(const std::string filename, const std::string output_filename)
{
	Polyhedron tmesh;
	if (!CGAL::Polygon_mesh_processing::IO::read_polygon_mesh(filename, tmesh))
	{
		std::cerr << "Invalid input." << std::endl;
		return false;
	}

	Skeleton skeleton;
	try {
		Skeletonization mcs(tmesh);
		mcs.set_quality_speed_tradeoff(Quality_Speed_Tradeoff);
		mcs.set_medially_centered_speed_tradeoff(Medially_centered_speed_tradeoff);
		if (!contract_with_timeout(mcs, 60.0)) {
			return false;
		}
		mcs.convert_to_skeleton(skeleton);
	}
	catch (const std::exception&) {
		return false;
	}

	std::ofstream output(output_filename);
	Display_polylines display(skeleton, output);
	CGAL::split_graph_into_polylines(skeleton, display);
	output.close();

	return true;
}

//////////End Extract Skeleton Functor/////////////

//////////On-Demand Subset Builders (Memory Optimized)/////////////

void indexRegionCells()
{
	vtkDataArray* regColorIds = DATASET->GetCellData()->GetArray("RegionIds");
	vtkIdType numCells = DATASET->GetNumberOfCells();
	for (vtkIdType cellId = 0; cellId < numCells; ++cellId) {
		vtkIdType regionId = static_cast<vtkIdType>(regColorIds->GetTuple1(cellId));
		if (regionId >= 0) {
			regionCellIdsMap[regionId].push_back(cellId);
		}
	}
}

void indexContourCells()
{
	vtkDataArray* regColorIds = ISOSURFACES->GetCellData()->GetArray("SurfaceRegionIds");
	vtkIdType numCells = ISOSURFACES->GetNumberOfCells();
	for (vtkIdType cellId = 0; cellId < numCells; ++cellId) {
		vtkIdType contourId = static_cast<vtkIdType>(regColorIds->GetTuple1(cellId));
		if (contourId >= 0) {
			isosurfaceCellIdsMap[contourId].push_back(cellId);
		}
	}
}

vtkSmartPointer<vtkUnstructuredGrid> buildGridFromRegions(const std::set<vtkIdType>& regionIds)
{
	vtkIdType estimatedCells = 0;
	for (vtkIdType regId : regionIds) {
		auto it = regionCellIdsMap.find(regId);
		if (it != regionCellIdsMap.end()) {
			estimatedCells += static_cast<vtkIdType>(it->second.size());
		}
	}

	auto grid = vtkSmartPointer<vtkUnstructuredGrid>::New();
	if (estimatedCells == 0) return grid;

	vtkNew<vtkPoints> pts;
	pts->Allocate(estimatedCells * 4);

	vtkNew<vtkCellArray> cells;
	cells->AllocateEstimate(estimatedCells, 8);

	vtkPointData* outPD = grid->GetPointData();
	vtkCellData* outCD = grid->GetCellData();
	outPD->CopyAllocate(DATASET->GetPointData(), estimatedCells * 4);
	outCD->CopyAllocate(DATASET->GetCellData(), estimatedCells);

	std::unordered_map<vtkIdType, vtkIdType> globalToLocalPt;
	globalToLocalPt.reserve(estimatedCells * 4);

	vtkNew<vtkIdList> ptIds;
	std::vector<int> cellTypes;
	cellTypes.reserve(estimatedCells);

	for (vtkIdType regId : regionIds) {
		auto it = regionCellIdsMap.find(regId);
		if (it == regionCellIdsMap.end()) continue;

		for (vtkIdType cellId : it->second) {
			DATASET->GetCellPoints(cellId, ptIds);
			vtkIdType npts = ptIds->GetNumberOfIds();
			vtkIdType localPts[16];

			for (vtkIdType j = 0; j < npts; ++j) {
				vtkIdType gId = ptIds->GetId(j);
				auto res = globalToLocalPt.try_emplace(gId, pts->GetNumberOfPoints());
				if (res.second) {
					pts->InsertNextPoint(DATASET->GetPoint(gId));
					outPD->CopyData(DATASET->GetPointData(), gId, res.first->second);
				}
				localPts[j] = res.first->second;
			}

			vtkIdType newCellId = cells->InsertNextCell(npts, localPts);
			cellTypes.push_back(DATASET->GetCellType(cellId));
			outCD->CopyData(DATASET->GetCellData(), cellId, newCellId);
		}
	}

	pts->Squeeze();
	cells->Squeeze();
	outPD->Squeeze();
	outCD->Squeeze();

	grid->SetPoints(pts);
	grid->SetCells(cellTypes.data(), cells);
	grid->Squeeze();
	return grid;
}

vtkSmartPointer<vtkPolyData> buildIsosurfaceFromIds(const std::unordered_set<int>& colorIds)
{
	auto poly = vtkSmartPointer<vtkPolyData>::New();
	vtkNew<vtkPoints> pts;
	vtkNew<vtkCellArray> polys;

	std::unordered_map<vtkIdType, vtkIdType> globalToLocalPt;
	vtkNew<vtkIdList> ptIds;

	for (int cId : colorIds) {
		auto it = isosurfaceCellIdsMap.find(cId);
		if (it == isosurfaceCellIdsMap.end()) continue;

		for (vtkIdType cellId : it->second) {
			ISOSURFACES->GetCellPoints(cellId, ptIds);
			vtkIdType npts = ptIds->GetNumberOfIds();
			std::vector<vtkIdType> localPts(npts);

			for (vtkIdType j = 0; j < npts; ++j) {
				vtkIdType gId = ptIds->GetId(j);
				auto res = globalToLocalPt.try_emplace(gId, pts->GetNumberOfPoints());
				if (res.second) {
					pts->InsertNextPoint(ISOSURFACES->GetPoint(gId));
				}
				localPts[j] = res.first->second;
			}
			polys->InsertNextCell(npts, localPts.data());
		}
	}

	pts->Squeeze();
	polys->Squeeze();
	poly->SetPoints(pts);
	poly->SetPolys(polys);
	return poly;
}

bool inspectRegionCells(const std::vector<vtkIdType>& cellIds, double& zMinOut, double& zMaxOut, double& lengthOut)
{
	vtkDataArray* oyfArray = DATASET->GetPointData()->GetArray("oyf");
	double oyfAvg = 0.0;
	vtkIdType count = 0;
	double bounds[6] = {
		VTK_DOUBLE_MAX, VTK_DOUBLE_MIN,
		VTK_DOUBLE_MAX, VTK_DOUBLE_MIN,
		VTK_DOUBLE_MAX, VTK_DOUBLE_MIN
	};

	vtkNew<vtkIdList> ptIds;
	double pt[3];
	for (vtkIdType cellId : cellIds) {
		DATASET->GetCellPoints(cellId, ptIds);
		for (vtkIdType j = 0; j < ptIds->GetNumberOfIds(); ++j) {
			vtkIdType pid = ptIds->GetId(j);
			oyfAvg += oyfArray->GetTuple1(pid);
			count++;
			DATASET->GetPoint(pid, pt);
			bounds[0] = std::min(bounds[0], pt[0]); bounds[1] = std::max(bounds[1], pt[0]);
			bounds[2] = std::min(bounds[2], pt[1]); bounds[3] = std::max(bounds[3], pt[1]);
			bounds[4] = std::min(bounds[4], pt[2]); bounds[5] = std::max(bounds[5], pt[2]);
		}
	}

	if (count == 0 || (oyfAvg / count) <= 0.0) {
		return false;
	}

	zMinOut = bounds[4];
	zMaxOut = bounds[5];
	lengthOut = std::sqrt(
		(bounds[1] - bounds[0]) * (bounds[1] - bounds[0]) +
		(bounds[3] - bounds[2]) * (bounds[3] - bounds[2]) +
		(bounds[5] - bounds[4]) * (bounds[5] - bounds[4]));
	return true;
}

//////////End Subset Builders/////////////

void RemoveCycles(vtkPolyData* inputPolyData)
{
	std::unordered_map<vtkIdType, std::unordered_set<vtkIdType>> adjacency;
	auto lines = inputPolyData->GetLines();
	lines->InitTraversal();

	vtkIdType npts;
	const vtkIdType* pts;
	while (lines->GetNextCell(npts, pts))
	{
		if (npts != 2) continue;
		vtkIdType p0 = pts[0];
		vtkIdType p1 = pts[1];
		adjacency[p0].insert(p1);
		adjacency[p1].insert(p0);
	}

	std::unordered_set<vtkIdType> visited;
	std::unordered_set<vtkIdType> recStack;
	std::set<std::pair<vtkIdType, vtkIdType>> edgesToRemove;

	std::function<void(vtkIdType, vtkIdType)> dfs = [&](vtkIdType current, vtkIdType parent)
		{
			visited.insert(current);
			recStack.insert(current);

			for (auto neighbor : adjacency[current])
			{
				if (neighbor == parent) continue;

				if (recStack.find(neighbor) != recStack.end())
				{
					edgesToRemove.insert(std::minmax(current, neighbor));
				}
				else if (visited.find(neighbor) == visited.end())
				{
					dfs(neighbor, current);
				}
			}

			recStack.erase(current);
		};

	for (const auto& kv : adjacency)
	{
		vtkIdType pointId = kv.first;
		if (visited.find(pointId) == visited.end())
		{
			dfs(pointId, -1);
		}
	}

	vtkNew<vtkCellArray> newLines;
	lines->InitTraversal();
	while (lines->GetNextCell(npts, pts))
	{
		if (npts != 2) continue;
		auto e = std::minmax(pts[0], pts[1]);
		if (edgesToRemove.find(e) == edgesToRemove.end())
		{
			newLines->InsertNextCell(2, pts);
		}
	}

	inputPolyData->SetLines(newLines);
	inputPolyData->Modified();
}

void RemoveCycles2(vtkPolyData* inputPolyData)
{
	std::unordered_map<vtkIdType, std::unordered_set<vtkIdType>> adjacency;
	auto lines = inputPolyData->GetLines();
	lines->InitTraversal();

	vtkIdType npts;
	const vtkIdType* pts;
	while (lines->GetNextCell(npts, pts))
	{
		if (npts != 2) continue;
		vtkIdType p0 = pts[0];
		vtkIdType p1 = pts[1];
		adjacency[p0].insert(p1);
		adjacency[p1].insert(p0);
	}

	std::unordered_set<vtkIdType> visited;
	std::unordered_set<vtkIdType> recStack;
	std::set<std::pair<vtkIdType, vtkIdType>> edgesToRemove;

	std::function<void(vtkIdType, vtkIdType)> dfs = [&](vtkIdType current, vtkIdType parent)
		{
			visited.insert(current);
			recStack.insert(current);

			for (auto neighbor : adjacency[current])
			{
				if (neighbor == parent) continue;

				if (recStack.find(neighbor) != recStack.end())
				{
					edgesToRemove.insert(std::minmax(current, neighbor));
				}
				else if (visited.find(neighbor) == visited.end())
				{
					dfs(neighbor, current);
				}
			}

			recStack.erase(current);
		};

	for (const auto& kv : adjacency)
	{
		vtkIdType pointId = kv.first;
		if (visited.find(pointId) == visited.end())
		{
			dfs(pointId, -1);
		}
	}

	auto points = inputPolyData->GetPoints();
	double totalLength = 0.0;
	double cycleLength = 0.0;

	lines->InitTraversal();
	while (lines->GetNextCell(npts, pts))
	{
		if (npts != 2) continue;

		double p0[3], p1[3];
		points->GetPoint(pts[0], p0);
		points->GetPoint(pts[1], p1);

		double len = std::sqrt(vtkMath::Distance2BetweenPoints(p0, p1));
		totalLength += len;

		auto e = std::minmax(pts[0], pts[1]);
		if (edgesToRemove.find(e) != edgesToRemove.end())
		{
			cycleLength += len;
		}
	}

	bool removeCycles = (totalLength > 0.0) && (cycleLength / totalLength < 0.05);

	vtkNew<vtkCellArray> newLines;
	lines->InitTraversal();
	while (lines->GetNextCell(npts, pts))
	{
		if (npts != 2) continue;

		auto e = std::minmax(pts[0], pts[1]);
		bool isCycleEdge = (edgesToRemove.find(e) != edgesToRemove.end());

		if (!removeCycles || !isCycleEdge)
		{
			newLines->InsertNextCell(2, pts);
		}
	}

	inputPolyData->SetLines(newLines);
	inputPolyData->Modified();
}

void extractSkeleton(vtkPolyData* surface, vtkPolyData* skel)
{
	std::string filename = "mesh";
	std::string ext = ".stl";
	std::string mesh_filename_wExt = filename + ext;

	vtkNew<vtkSTLWriter> stlWriter;
	stlWriter->SetFileName(mesh_filename_wExt.c_str());
	stlWriter->SetInputData(surface);
	stlWriter->SetFileTypeToBinary();
	stlWriter->Write();

	std::string skel_output_path = filename + ".txt";
	bool success = getSkeleton(mesh_filename_wExt, skel_output_path);

	if (!success)
	{
		return;
	}

	readSkelInfo(skel_output_path, skel);

	std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
	vtkNew<vtkCleanPolyData> clean;
	clean->SetInputData(skel);
	clean->PointMergingOn();
	clean->Update();

	vtkNew<vtkStripper> stripper;
	stripper->SetInputData(clean->GetOutput());
	stripper->JoinContiguousSegmentsOn();
	stripper->Update();

	if (stripper->GetOutput()->GetNumberOfCells() == 0) {
		return;
	}

	vtkNew<vtkSmoothPolyDataFilter> smoothFilter;
	smoothFilter->SetInputData(stripper->GetOutput());
	smoothFilter->SetNumberOfIterations(25);
	smoothFilter->SetRelaxationFactor(0.75);
	smoothFilter->BoundarySmoothingOn();
	smoothFilter->SetEdgeAngle(270);
	smoothFilter->Update();

	std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
	smoothFilterTime += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();

	refineSkeleton(smoothFilter->GetOutput());

	vtkNew<vtkTriangleFilter> triangleFilter;
	triangleFilter->SetInputData(smoothFilter->GetOutput());
	triangleFilter->Update();

	skel->DeepCopy(triangleFilter->GetOutput());
}

void RandomColors(vtkLookupTable* lut, int numberOfColors)
{
	vtkNew<vtkNamedColors> colors;
	lut->SetTableValue(0, colors->GetColor4d("Black").GetData());
	lut->SetTableValue(1, colors->GetColor4d("Banana").GetData());
	lut->SetTableValue(2, colors->GetColor4d("Tomato").GetData());
	lut->SetTableValue(3, colors->GetColor4d("Wheat").GetData());
	lut->SetTableValue(4, colors->GetColor4d("Lavender").GetData());
	lut->SetTableValue(5, colors->GetColor4d("Flesh").GetData());
	lut->SetTableValue(6, colors->GetColor4d("Raspberry").GetData());
	lut->SetTableValue(7, colors->GetColor4d("Salmon").GetData());
	lut->SetTableValue(8, colors->GetColor4d("Mint").GetData());
	lut->SetTableValue(9, colors->GetColor4d("Peacock").GetData());

	vtkNew<vtkMinimalStandardRandomSequence> randomSequence;
	randomSequence->SetSeed(4355412);
	if (numberOfColors > 9)
	{
		for (auto i = 10; i < numberOfColors; ++i)
		{
			double r = randomSequence->GetRangeValue(0.6, 1.0); randomSequence->Next();
			double g = randomSequence->GetRangeValue(0.6, 1.0); randomSequence->Next();
			double b = randomSequence->GetRangeValue(0.6, 1.0); randomSequence->Next();
			lut->SetTableValue(i, r, g, b, 1.0);
		}
	}
}

void findEndPointsTriangle(vtkPolyData* skeleton, vtkIdType& minPtId, vtkSmartPointer<vtkIdList> endPointIds)
{
	double pt[3];
	float minX = std::numeric_limits<float>::max();
	vtkNew<vtkIdList> cellPtIds;
	vtkNew<vtkIdList> ptCellIds;
	for (int i = 0; i < skeleton->GetNumberOfCells(); i++)
	{
		skeleton->GetCellPoints(i, cellPtIds);
		skeleton->GetPoint(cellPtIds->GetId(0), pt);
		if (pt[0] < minX) {
			minX = pt[0];
			minPtId = cellPtIds->GetId(0);
		}
		skeleton->GetPointCells(cellPtIds->GetId(0), ptCellIds);
		if (ptCellIds->GetNumberOfIds() == 1) {
			endPointIds->InsertNextId(cellPtIds->GetId(0));
		}

		skeleton->GetPoint(cellPtIds->GetId(cellPtIds->GetNumberOfIds() - 1), pt);
		if (pt[0] < minX) {
			minX = pt[0];
			minPtId = cellPtIds->GetId(cellPtIds->GetNumberOfIds() - 1);
		}
		skeleton->GetPointCells(cellPtIds->GetId(cellPtIds->GetNumberOfIds() - 1), ptCellIds);
		if (ptCellIds->GetNumberOfIds() == 1) {
			endPointIds->InsertNextId(cellPtIds->GetId(cellPtIds->GetNumberOfIds() - 1));
		}
	}
}

void extractSurface(vtkDataSet* dataset, vtkPolyData* output)
{
	if (dataset->GetNumberOfPoints() == 0 || dataset->GetNumberOfCells() == 0)
	{
		return;
	}

	vtkNew<vtkGeometryFilter> surfaceFilter;
	surfaceFilter->SetInputData(dataset);
	surfaceFilter->Update();

	vtkNew<vtkTriangleFilter> triangleFilter;
	triangleFilter->SetInputData(surfaceFilter->GetOutput());
	triangleFilter->Update();

	vtkNew<ttkGeometrySmoother> smooth;
	smooth->SetInputData(triangleFilter->GetOutput());
	smooth->SetNumberOfIterations(10);
	smooth->Update();

	vtkNew<vtkPolyDataConnectivityFilter> surfaceConnectivity;
	surfaceConnectivity->SetInputData(smooth->GetOutput());
	surfaceConnectivity->ColorRegionsOff();
	surfaceConnectivity->SetExtractionModeToLargestRegion();
	surfaceConnectivity->Update();

	output->DeepCopy(surfaceConnectivity->GetOutput());
}

void extractIsosurface(vtkPolyData* surface, vtkPolyData* isosurface)
{
	vtkNew<vtkCellCenters> surfaceCellCenters;
	surfaceCellCenters->SetInputData(surface);
	surfaceCellCenters->Update();
	vtkPolyData* surfaceCenters = surfaceCellCenters->GetOutput();

	std::unordered_set<int> uniqueColorIds;
	vtkDataArray* surfaceColorIds = ISOSURFACES->GetCellData()->GetArray("SurfaceRegionIds");

	double pt[3], closestPoint[3];
	vtkIdType cellId;
	int subId;
	double dist2;
	for (int i = 0; i < surfaceCenters->GetNumberOfPoints(); ++i) {
		surfaceCenters->GetPoint(i, pt);
		isosurfacesCellLocator->FindClosestPoint(pt, closestPoint, cellId, subId, dist2);
		if (cellId >= 0) {
			int colorId = static_cast<int>(surfaceColorIds->GetTuple1(cellId));
			uniqueColorIds.insert(colorId);
		}
	}

	vtkSmartPointer<vtkPolyData> mergedIso = buildIsosurfaceFromIds(uniqueColorIds);
	isosurface->DeepCopy(mergedIso);
}

void addTypeArray(vtkPolyData* pd, const int& type)
{
	vtkNew<vtkIntArray> typeArray;
	typeArray->SetNumberOfComponents(1);
	typeArray->SetNumberOfTuples(pd->GetNumberOfCells());
	typeArray->SetName("VortexType");
	for (int j = 0; j < pd->GetNumberOfCells(); j++)
	{
		typeArray->SetTuple1(j, type);
	}
	pd->GetCellData()->AddArray(typeArray);
}

void getNewSurface(vtkDataSet* jointRegions, vtkPolyData* newSurface)
{
	vtkNew<vtkGeometryFilter> surfaceFilter;
	surfaceFilter->SetInputData(jointRegions);
	surfaceFilter->Update();

	vtkNew<vtkTriangleFilter> triangleFilter;
	triangleFilter->SetInputData(surfaceFilter->GetOutput());
	triangleFilter->Update();

	vtkNew<ttkGeometrySmoother> smooth;
	smooth->SetInputData(triangleFilter->GetOutput());
	smooth->SetNumberOfIterations(10);
	smooth->Update();

	vtkNew<vtkPolyDataConnectivityFilter> connFil;
	connFil->SetInputData(smooth->GetOutput());
	connFil->SetExtractionModeToLargestRegion();
	connFil->ColorRegionsOff();
	connFil->Update();

	newSurface->DeepCopy(connFil->GetOutput());
}

void fillHoles(vtkPolyData* isosurface, bool smooth = false)
{
	vtkNew<vtkPolyDataConnectivityFilter> larConnFil;
	larConnFil->SetInputData(isosurface);
	larConnFil->SetExtractionModeToLargestRegion();
	larConnFil->ColorRegionsOff();
	larConnFil->Update();

	vtkNew<vtkFillHolesFilter> fillHolesFilter;
	fillHolesFilter->SetInputData(larConnFil->GetOutput());
	fillHolesFilter->SetHoleSize(100000.0);
	fillHolesFilter->Update();

	vtkNew<vtkTriangleFilter> triangleFilter;
	triangleFilter->SetInputData(fillHolesFilter->GetOutput());
	triangleFilter->Update();
	isosurface->DeepCopy(triangleFilter->GetOutput());
	if (isosurface->GetNumberOfPoints() == 0 || isosurface->GetNumberOfCells() == 0) {
		return;
	}

	if (smooth) {
		vtkNew<ttkGeometrySmoother> smoothFilter;
		smoothFilter->SetInputData(triangleFilter->GetOutput());
		smoothFilter->SetNumberOfIterations(2);
		smoothFilter->Update();
		isosurface->DeepCopy(smoothFilter->GetOutput());
	}
}

bool IsAnyCellIntersectingBox(vtkSmartPointer<vtkPolyData> polydata, const double bbox[6])
{
	if (!polydata || polydata->GetNumberOfCells() == 0)
	{
		return false;
	}

	vtkNew<vtkBox> box;
	box->SetBounds(bbox);

	vtkNew<vtkExtractGeometry> extractGeometry;
	extractGeometry->SetInputData(polydata);
	extractGeometry->SetImplicitFunction(box);
	extractGeometry->ExtractInsideOn();
	extractGeometry->ExtractBoundaryCellsOn();
	extractGeometry->Update();

	return (extractGeometry->GetOutput() && extractGeometry->GetOutput()->GetNumberOfCells() > 0);
}

void constructSurface(vtkDataSet* jointRegions, vtkPolyData* isosurface, vtkPolyData* newSurface)
{
	vtkNew<vtkConnectivityFilter> isoConnFil;
	isoConnFil->SetInputData(isosurface);
	isoConnFil->SetExtractionModeToAllRegions();
	isoConnFil->ColorRegionsOn();
	isoConnFil->Update();

	if (isoConnFil->GetNumberOfExtractedRegions() == 1) {
		return;
	}

	vtkDataSet* isosurfaceDataset = isoConnFil->GetOutput();
	vtkPointSet* PS = vtkPointSet::SafeDownCast(isosurfaceDataset);
	PS->EditableOff();

	vtkNew<vtkStaticCellLocator> cellLocator;
	cellLocator->SetDataSet(PS);
	cellLocator->BuildLocator();
	PS->SetCellLocator(cellLocator);

	vtkDataArray* regionIdArr = isosurfaceDataset->GetCellData()->GetArray("RegionId");

	vtkNew<vtkCellCenters> cellCenters;
	cellCenters->SetInputData(jointRegions);
	cellCenters->Update();
	vtkDataSet* centers = cellCenters->GetOutput();

	vtkNew<vtkIntArray> colorIdsArray;
	colorIdsArray->SetNumberOfComponents(1);
	colorIdsArray->SetNumberOfTuples(jointRegions->GetNumberOfCells());
	colorIdsArray->SetName("ColorIds");

	std::unordered_map<int, int> colorIdsCount;
	double pt[3], closestPoint[3];
	vtkIdType cellId;
	int subId, colorId;
	double dist2;
	for (int i = 0; i < jointRegions->GetNumberOfCells(); ++i) {
		centers->GetPoint(i, pt);
		cellLocator->FindClosestPoint(pt, closestPoint, cellId, subId, dist2);
		colorId = static_cast<int>(regionIdArr->GetTuple1(cellId));
		colorIdsArray->SetTuple1(i, colorId);
		colorIdsCount[colorId]++;
	}
	jointRegions->GetCellData()->AddArray(colorIdsArray);

	int maxColorIdsCount = 0;
	int maxColorId = -1;
	for (const auto& pair : colorIdsCount) {
		if (pair.second > maxColorIdsCount) {
			maxColorIdsCount = pair.second;
			maxColorId = pair.first;
		}
	}

	vtkNew<vtkThreshold> threshold1;
	threshold1->SetInputData(jointRegions);
	threshold1->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "ColorIds");
	threshold1->SetLowerThreshold(maxColorId);
	threshold1->SetUpperThreshold(maxColorId);
	threshold1->Update();
	jointRegions->DeepCopy(threshold1->GetOutput());

	vtkNew<vtkGeometryFilter> surfaceFilter;
	surfaceFilter->SetInputData(threshold1->GetOutput());
	surfaceFilter->Update();

	vtkNew<vtkTriangleFilter> triangleFilter;
	triangleFilter->SetInputData(surfaceFilter->GetOutput());
	triangleFilter->Update();

	vtkNew<ttkGeometrySmoother> smooth;
	smooth->SetInputData(triangleFilter->GetOutput());
	smooth->SetNumberOfIterations(10);
	smooth->Update();

	vtkNew<vtkPolyDataConnectivityFilter> connFil;
	connFil->SetInputData(smooth->GetOutput());
	connFil->SetExtractionModeToLargestRegion();
	connFil->ColorRegionsOff();
	connFil->Update();

	newSurface->DeepCopy(connFil->GetOutput());

	vtkNew<vtkPolyDataConnectivityFilter> larConnFil;
	larConnFil->SetInputData(isosurface);
	larConnFil->SetExtractionModeToLargestRegion();
	larConnFil->ColorRegionsOff();
	larConnFil->Update();
	isosurface->DeepCopy(larConnFil->GetOutput());

	jointRegions->GetCellData()->RemoveArray("ColorIds");
	newSurface->GetCellData()->RemoveArray("ColorIds");
}

void constructSurfaceSmooth(vtkDataSet* jointRegions, vtkPolyData* isosurface, vtkPolyData* newSurface, vtkPolyData* streamLines)
{
	vtkNew<vtkConnectivityFilter> isoConnFil;
	isoConnFil->SetInputData(isosurface);
	isoConnFil->SetExtractionModeToAllRegions();
	isoConnFil->ColorRegionsOn();
	isoConnFil->Update();

	int numRegions = isoConnFil->GetNumberOfExtractedRegions();
	if (numRegions <= 1) {
		return;
	}

	vtkDataSet* isosurfaceDataset = isoConnFil->GetOutput();
	vtkDataArray* regionIdArr = isosurfaceDataset->GetCellData()->GetArray("RegionId");

	vtkPointSet* PS = vtkPointSet::SafeDownCast(isosurfaceDataset);
	PS->EditableOff();
	vtkNew<vtkStaticCellLocator> cellLocator;
	cellLocator->SetDataSet(PS);
	cellLocator->BuildLocator();
	PS->SetCellLocator(cellLocator);

	vtkNew<vtkCellCenters> cellCenters;
	cellCenters->SetInputData(jointRegions);
	cellCenters->Update();
	vtkDataSet* centers = cellCenters->GetOutput();

	vtkNew<vtkIntArray> colorIdsArray;
	colorIdsArray->SetNumberOfComponents(1);
	colorIdsArray->SetNumberOfTuples(jointRegions->GetNumberOfCells());
	colorIdsArray->SetName("ColorIds");

	double pt[3], closestPoint[3];
	vtkIdType cellId;
	int subId, colorId;
	double dist2;

	for (int i = 0; i < jointRegions->GetNumberOfCells(); ++i) {
		centers->GetPoint(i, pt);
		cellLocator->FindClosestPoint(pt, closestPoint, cellId, subId, dist2);
		colorId = static_cast<int>(regionIdArr->GetTuple1(cellId));
		colorIdsArray->SetTuple1(i, colorId);
	}
	jointRegions->GetCellData()->AddArray(colorIdsArray);

	std::unordered_set<int> validRegionIds;
	for (int r = 0; r < numRegions; ++r)
	{
		vtkNew<vtkThreshold> regionThreshold;
		regionThreshold->SetInputData(isosurfaceDataset);
		regionThreshold->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "RegionId");
		regionThreshold->SetLowerThreshold(r);
		regionThreshold->SetUpperThreshold(r);
		regionThreshold->Update();

		double rBbox[6];
		regionThreshold->GetOutput()->GetBounds(rBbox);

		if (IsAnyCellIntersectingBox(streamLines, rBbox))
		{
			validRegionIds.insert(r);
		}
	}

	if (validRegionIds.empty()) {
		jointRegions->GetCellData()->RemoveArray("ColorIds");
		return;
	}

	for (int i = 0; i < jointRegions->GetNumberOfCells(); ++i) {
		colorId = static_cast<int>(colorIdsArray->GetTuple1(i));
		if (validRegionIds.count(colorId) == 0) {
			colorIdsArray->SetTuple1(i, -1);
		}
	}

	for (int i = 0; i < isosurfaceDataset->GetNumberOfCells(); ++i) {
		vtkIdType regionId = static_cast<vtkIdType>(regionIdArr->GetTuple1(i));
		if (validRegionIds.count(regionId) == 0) {
			regionIdArr->SetTuple1(i, -1);
		}
	}

	vtkNew<vtkThreshold> threshold1;
	threshold1->SetInputData(jointRegions);
	threshold1->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "ColorIds");
	threshold1->SetLowerThreshold(0);
	threshold1->SetUpperThreshold(numRegions);
	threshold1->Update();

	vtkNew<vtkConnectivityFilter> connFil;
	connFil->SetInputData(threshold1->GetOutput());
	connFil->SetExtractionModeToLargestRegion();
	connFil->ColorRegionsOff();
	connFil->Update();

	jointRegions->DeepCopy(connFil->GetOutput());

	vtkNew<vtkGeometryFilter> surfaceFilter;
	surfaceFilter->SetInputData(jointRegions);
	surfaceFilter->Update();

	vtkNew<vtkTriangleFilter> triangleFilter;
	triangleFilter->SetInputData(surfaceFilter->GetOutput());
	triangleFilter->Update();

	vtkNew<ttkGeometrySmoother> smooth;
	smooth->SetInputData(triangleFilter->GetOutput());
	smooth->SetNumberOfIterations(10);
	smooth->Update();

	vtkNew<vtkPolyDataConnectivityFilter> connSurfFil;
	connSurfFil->SetInputData(smooth->GetOutput());
	connSurfFil->ColorRegionsOff();
	connSurfFil->SetExtractionModeToLargestRegion();
	connSurfFil->Update();
	newSurface->DeepCopy(connSurfFil->GetOutput());

	vtkNew<vtkThreshold> thresholdIso;
	thresholdIso->SetInputData(isoConnFil->GetOutput());
	thresholdIso->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "RegionId");
	thresholdIso->SetLowerThreshold(0);
	thresholdIso->SetUpperThreshold(numRegions);
	thresholdIso->Update();

	vtkNew<vtkConnectivityFilter> connIsoFil;
	connIsoFil->SetInputData(thresholdIso->GetOutput());
	connIsoFil->SetExtractionModeToLargestRegion();
	connIsoFil->ColorRegionsOff();
	connIsoFil->Update();

	vtkNew<vtkGeometryFilter> isoGeoFilter;
	isoGeoFilter->SetInputData(connIsoFil->GetOutput());
	isoGeoFilter->Update();

	isosurface->DeepCopy(isoGeoFilter->GetOutput());

	jointRegions->GetCellData()->RemoveArray("ColorIds");
	newSurface->GetCellData()->RemoveArray("ColorIds");
}

float getSkeletonLength(vtkDataSet* skeleton)
{
	float length = 0.0;
	vtkNew<vtkIdList> cellPtIds;
	double pt1[3], pt2[3];
	for (int i = 0; i < skeleton->GetNumberOfCells(); i++)
	{
		skeleton->GetCellPoints(i, cellPtIds);
		skeleton->GetPoint(cellPtIds->GetId(0), pt1);
		skeleton->GetPoint(cellPtIds->GetId(1), pt2);
		length += vtkMath::Distance2BetweenPoints(pt1, pt2);
	}
	return length;
}

void ExtractRegions(vtkUnstructuredGrid* inputGrid, int& numRegions,
	std::vector<vtkSmartPointer<vtkUnstructuredGrid>>& regions)
{
	vtkDataArray* regionArray = inputGrid->GetCellData()->GetArray("RegionId");

	std::vector<std::map<vtkIdType, vtkIdType>> globalToLocalPointMap(numRegions);
	std::vector<vtkSmartPointer<vtkPoints>> regionPoints(numRegions);
	std::vector<vtkSmartPointer<vtkCellArray>> regionCells(numRegions);
	std::vector<vtkSmartPointer<vtkPointData>> regionPointData(numRegions);
	std::vector<vtkSmartPointer<vtkCellData>> regionCellData(numRegions);

	for (int r = 0; r < numRegions; ++r) {
		regionPoints[r] = vtkSmartPointer<vtkPoints>::New();
		regionCells[r] = vtkSmartPointer<vtkCellArray>::New();
		regionPointData[r] = vtkSmartPointer<vtkPointData>::New();
		regionPointData[r]->CopyAllocate(inputGrid->GetPointData());
		regionCellData[r] = vtkSmartPointer<vtkCellData>::New();
		regionCellData[r]->CopyAllocate(inputGrid->GetCellData());
	}

	vtkNew<vtkIdList> pointIds;

	for (vtkIdType cellId = 0; cellId < inputGrid->GetNumberOfCells(); ++cellId) {
		int regionId = static_cast<int>(regionArray->GetTuple1(cellId));
		inputGrid->GetCellPoints(cellId, pointIds);

		std::vector<vtkIdType> localPtIds(pointIds->GetNumberOfIds());

		for (vtkIdType j = 0; j < pointIds->GetNumberOfIds(); ++j) {
			vtkIdType globalId = pointIds->GetId(j);

			if (globalToLocalPointMap[regionId].find(globalId) == globalToLocalPointMap[regionId].end()) {
				vtkIdType newId = regionPoints[regionId]->InsertNextPoint(inputGrid->GetPoint(globalId));
				globalToLocalPointMap[regionId][globalId] = newId;
				regionPointData[regionId]->CopyData(inputGrid->GetPointData(), globalId, newId);
			}

			localPtIds[j] = globalToLocalPointMap[regionId][globalId];
		}

		regionCells[regionId]->InsertNextCell(static_cast<vtkIdType>(localPtIds.size()), localPtIds.data());
		regionCellData[regionId]->CopyData(inputGrid->GetCellData(), cellId, regionCells[regionId]->GetNumberOfCells() - 1);
	}

	for (int r = 0; r < numRegions; ++r) {
		regions[r] = vtkSmartPointer<vtkUnstructuredGrid>::New();
		regions[r]->SetPoints(regionPoints[r]);
		regions[r]->SetCells(VTK_LINE, regionCells[r]);
		regionPointData[r]->Squeeze();
		regionCellData[r]->Squeeze();
		regions[r]->GetPointData()->DeepCopy(regionPointData[r]);
		regions[r]->GetCellData()->DeepCopy(regionCellData[r]);
	}
}

float checkVortexConsistency(vtkPolyData* skeleton)
{
	double pt1[3], pt2[3], currVec[3], vortVec[3];
	vtkDataArray* vorticityArray = skeleton->GetPointData()->GetArray("vorticity");
	skeleton->GetPoint(0, pt1);
	skeleton->GetPoint(skeleton->GetNumberOfPoints() - 1, pt2);
	int startIdx = (pt1[1] > pt2[1]) ? (skeleton->GetNumberOfPoints() - 1) : 0;

	int countPos = 0, countNeg = 0;
	for (int i = 0; i < skeleton->GetNumberOfPoints() - 1; i++) {
		skeleton->GetPoint(std::abs(i - startIdx), pt1);
		skeleton->GetPoint(std::abs(i - startIdx + 1), pt2);
		vorticityArray->GetTuple(std::abs(i - startIdx), vortVec);
		currVec[0] = pt2[0] - pt1[0];
		currVec[1] = pt2[1] - pt1[1];
		currVec[2] = pt2[2] - pt1[2];
		vtkMath::Normalize(vortVec);
		vtkMath::Normalize(currVec);
		float dot = vtkMath::Dot(vortVec, currVec);
		if (dot > 0.5) countPos++;
		else if (dot < -0.5) countNeg++;
	}
	float numCells = skeleton->GetNumberOfCells();
	return std::max((float)countPos / numCells, (float)countNeg / numCells);
}

double getHausDist(vtkPolyData* candidateSkel, vtkPolyData* streamlines)
{
	vtkNew<vtkHausdorffDistancePointSetFilter> distance;
	distance->SetInputData(0, candidateSkel);
	distance->SetInputData(1, streamlines);
	distance->Update();

	return static_cast<vtkPointSet*>(distance->GetOutput(0))
		->GetFieldData()
		->GetArray("HausdorffDistance")
		->GetComponent(0, 0);
}

bool checkForHairpinType(vtkPolyData* skeleton, int& type)
{
	float totalLen = getSkeletonLength(skeleton);
	float lenUpTh = totalLen * 0.0;
	float lenBotTh = totalLen * 0.0;

	vtkNew<vtkThreshold> threshold1;
	threshold1->SetInputData(skeleton);
	threshold1->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "cellDir");
	threshold1->SetLowerThreshold(1);
	threshold1->SetUpperThreshold(1);
	threshold1->Update();

	vtkNew<vtkConnectivityFilter> connFilter1;
	connFilter1->SetInputData(threshold1->GetOutput());
	connFilter1->SetExtractionModeToAllRegions();
	connFilter1->ColorRegionsOn();
	connFilter1->Update();

	int numRegs = connFilter1->GetNumberOfExtractedRegions();
	std::vector<vtkSmartPointer<vtkUnstructuredGrid>> regions1(numRegs);
	ExtractRegions(vtkUnstructuredGrid::SafeDownCast(connFilter1->GetOutput()), numRegs, regions1);

	vtkNew<vtkUnstructuredGrid> spanwiseSegment;
	double spanwiseZMax = skeleton->GetBounds()[4];
	for (const auto& region : regions1) {
		if (getSkeletonLength(region) < lenBotTh) continue;
		if (spanwiseZMax < region->GetBounds()[5]) {
			spanwiseSegment->DeepCopy(region);
			spanwiseZMax = region->GetBounds()[5];
		}
	}
	regions1.clear();

	if (spanwiseSegment->GetNumberOfCells() == 0) return false;

	vtkDataArray* spOyfs = spanwiseSegment->GetPointData()->GetArray("oyf");
	float spOyfAvg = 0.0;
	for (int i = 0; i < spOyfs->GetNumberOfTuples(); i++) {
		spOyfAvg += spOyfs->GetTuple1(i);
	}
	spOyfAvg /= spOyfs->GetNumberOfTuples();
	if (spOyfAvg < 0.0) return false;

	vtkDataArray* segmentCellIdsArray = spanwiseSegment->GetCellData()->GetArray("cellIds");
	vtkIdType spanwiseMinCellId = skeleton->GetNumberOfCells();
	vtkIdType spanwiseMaxCellId = -1;
	for (int i = 0; i < segmentCellIdsArray->GetNumberOfTuples(); i++) {
		vtkIdType cellId = static_cast<vtkIdType>(segmentCellIdsArray->GetTuple1(i));
		if (cellId > spanwiseMaxCellId) spanwiseMaxCellId = cellId;
		if (cellId < spanwiseMinCellId) spanwiseMinCellId = cellId;
	}
	double spBounds[6];
	spanwiseSegment->GetBounds(spBounds);

	vtkNew<vtkThreshold> threshold2;
	threshold2->SetInputData(skeleton);
	threshold2->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "cellDir");
	threshold2->SetLowerThreshold(0);
	threshold2->SetUpperThreshold(0);
	threshold2->Update();

	vtkNew<vtkConnectivityFilter> connFilter2;
	connFilter2->SetInputData(threshold2->GetOutput());
	connFilter2->SetExtractionModeToAllRegions();
	connFilter2->ColorRegionsOn();
	connFilter2->Update();

	numRegs = connFilter2->GetNumberOfExtractedRegions();
	std::vector<vtkSmartPointer<vtkUnstructuredGrid>> regions2(numRegs);
	ExtractRegions(vtkUnstructuredGrid::SafeDownCast(connFilter2->GetOutput()), numRegs, regions2);

	vtkSmartPointer<vtkUnstructuredGrid> leftStreamwiseSection = vtkSmartPointer<vtkUnstructuredGrid>::New();
	vtkSmartPointer<vtkUnstructuredGrid> rightStreamwiseSection = vtkSmartPointer<vtkUnstructuredGrid>::New();
	float longestLeftSide = 0.0, longestRightSide = 0.0;

	for (const auto& region : regions2)
	{
		float legLen = getSkeletonLength(region);
		if (legLen < lenBotTh) continue;

		vtkDataArray* segIds = region->GetCellData()->GetArray("cellIds");
		vtkIdType minCellId = skeleton->GetNumberOfCells();
		vtkIdType maxCellId = -1;
		for (int i = 0; i < segIds->GetNumberOfTuples(); i++) {
			vtkIdType cellId = static_cast<vtkIdType>(segIds->GetTuple1(i));
			if (cellId > maxCellId) maxCellId = cellId;
			if (cellId < minCellId) minCellId = cellId;
		}

		if (minCellId > spanwiseMaxCellId && longestLeftSide < legLen)
		{
			longestLeftSide = legLen;
			leftStreamwiseSection->DeepCopy(region);
		}
		if (maxCellId < spanwiseMinCellId && longestRightSide < legLen)
		{
			longestRightSide = legLen;
			rightStreamwiseSection->DeepCopy(region);
		}
	}
	regions2.clear();

	int numLegs;
	int behindLegs;
	int belowLegs;
	float legLen;
	vtkSmartPointer<vtkUnstructuredGrid> legSection = nullptr;
	double legBounds[6];
	double st1Bounds[6], st2Bounds[6];

	if (longestLeftSide > 0.0 && longestRightSide > 0.0)
	{
		numLegs = 2;
		leftStreamwiseSection->GetBounds(st1Bounds);
		rightStreamwiseSection->GetBounds(st2Bounds);

		if (st1Bounds[3] < st2Bounds[3])
		{
			std::swap(leftStreamwiseSection, rightStreamwiseSection);
		}
		leftStreamwiseSection->GetBounds(st1Bounds);
		rightStreamwiseSection->GetBounds(st2Bounds);
		float leftLegLen = getSkeletonLength(leftStreamwiseSection);
		float rightLegLen = getSkeletonLength(rightStreamwiseSection);

		if (spBounds[5] - st1Bounds[5] > 0 && spBounds[5] - st2Bounds[5] > 0) {
			belowLegs = 2;
		}
		else if (spBounds[5] - st1Bounds[5] < 0 && spBounds[5] - st2Bounds[5] > 0) {
			if (leftLegLen < lenUpTh) {
				if (rightLegLen < lenBotTh) return false;
				legSection = rightStreamwiseSection;
				legLen = rightLegLen;
				legSection->GetBounds(legBounds);
				belowLegs = 1;
			}
			else {
				return false;
			}
		}
		else if (spBounds[5] - st1Bounds[5] > 0 && spBounds[5] - st2Bounds[5] < 0) {
			if (rightLegLen < lenUpTh) {
				if (leftLegLen < lenBotTh) return false;
				legSection = leftStreamwiseSection;
				legLen = leftLegLen;
				legSection->GetBounds(legBounds);
				belowLegs = 1;
			}
			else {
				return false;
			}
		}
		else {
			return false;
		}

		if (spBounds[1] - st1Bounds[1] > 0 && spBounds[1] - st2Bounds[1] > 0)
		{
			behindLegs = 2;
		}
		else if (spBounds[1] - st1Bounds[1] < 0 && spBounds[1] - st2Bounds[1] > 0)
		{
			if (leftLegLen < lenUpTh) {
				if (rightLegLen < lenBotTh) return false;
				legSection = rightStreamwiseSection;
				legLen = rightLegLen;
				legSection->GetBounds(legBounds);
				behindLegs = 1;
			}
			else {
				return false;
			}
		}
		else if (spBounds[1] - st1Bounds[1] > 0 && spBounds[1] - st2Bounds[1] < 0)
		{
			if (rightLegLen < lenUpTh) {
				if (leftLegLen < lenBotTh) return false;
				legSection = leftStreamwiseSection;
				legLen = leftLegLen;
				legSection->GetBounds(legBounds);
				behindLegs = 1;
			}
			else {
				return false;
			}
		}
		else
		{
			return false;
		}

		vtkDataArray* leftLegVorticity = leftStreamwiseSection->GetPointData()->GetArray("vorticity");
		vtkDataArray* rightLegVorticity = rightStreamwiseSection->GetPointData()->GetArray("vorticity");
		float leftLegVorticityXAvg = 0.0, rightLegVorticityXAvg = 0.0;
		for (int i = 0; i < leftLegVorticity->GetNumberOfTuples(); i++) {
			leftLegVorticityXAvg += leftLegVorticity->GetTuple(i)[0];
		}
		leftLegVorticityXAvg /= leftLegVorticity->GetNumberOfTuples();

		for (int i = 0; i < rightLegVorticity->GetNumberOfTuples(); i++) {
			rightLegVorticityXAvg += rightLegVorticity->GetTuple(i)[0];
		}
		rightLegVorticityXAvg /= rightLegVorticity->GetNumberOfTuples();

		if (behindLegs == 2) {
			if (leftLegVorticityXAvg > 0) return false;
			if (rightLegVorticityXAvg < 0) return false;
		}
		else if (behindLegs == 1) {
			if (leftLegVorticityXAvg * rightLegVorticityXAvg < 0) return false;
		}
	}
	else if (longestLeftSide > 0.0 || longestRightSide > 0.0)
	{
		numLegs = 1;
		legSection = (longestLeftSide > 0.0) ? leftStreamwiseSection : rightStreamwiseSection;
		legLen = getSkeletonLength(legSection);
		legSection->GetBounds(legBounds);

		if (spBounds[5] - legBounds[5] < 0) return false;
		if (spBounds[1] - legBounds[1] < 0) return false;

		vtkDataArray* legVorticity = legSection->GetPointData()->GetArray("vorticity");
		float legVorticityXAvg = 0.0;
		for (int i = 0; i < legVorticity->GetNumberOfTuples(); i++) {
			legVorticityXAvg += legVorticity->GetTuple(i)[0];
		}
		legVorticityXAvg /= legVorticity->GetNumberOfTuples();

		if (legVorticityXAvg > 0 && spBounds[3] - legBounds[3] < 0) return false;
		else if (legVorticityXAvg < 0 && spBounds[3] - legBounds[3] > 0) return false;
	}
	else
	{
		numLegs = 0;
	}

	vtkNew<vtkThreshold> thresholdNeck;
	thresholdNeck->SetInputData(skeleton);
	thresholdNeck->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "cellDir");
	thresholdNeck->SetLowerThreshold(2);
	thresholdNeck->SetUpperThreshold(2);
	thresholdNeck->Update();

	vtkNew<vtkConnectivityFilter> connFilterNeck;
	connFilterNeck->SetInputData(thresholdNeck->GetOutput());
	connFilterNeck->SetExtractionModeToAllRegions();
	connFilterNeck->ColorRegionsOn();
	connFilterNeck->Update();

	numRegs = connFilterNeck->GetNumberOfExtractedRegions();
	std::vector<vtkSmartPointer<vtkUnstructuredGrid>> regions3(numRegs);
	ExtractRegions(vtkUnstructuredGrid::SafeDownCast(connFilterNeck->GetOutput()), numRegs, regions3);

	vtkSmartPointer<vtkUnstructuredGrid> leftNeckSection = vtkSmartPointer<vtkUnstructuredGrid>::New();
	vtkSmartPointer<vtkUnstructuredGrid> rightNeckSection = vtkSmartPointer<vtkUnstructuredGrid>::New();
	float leftNeckSide = 0.0, rightNeckSide = 0.0;

	for (const auto& region : regions3)
	{
		float neckLen = getSkeletonLength(region);
		if (neckLen < lenBotTh) continue;

		vtkDataArray* segIds = region->GetCellData()->GetArray("cellIds");
		vtkIdType minCellId = skeleton->GetNumberOfCells();
		vtkIdType maxCellId = -1;
		for (int i = 0; i < segIds->GetNumberOfTuples(); i++) {
			vtkIdType cellId = static_cast<vtkIdType>(segIds->GetTuple1(i));
			if (cellId > maxCellId) maxCellId = cellId;
			if (cellId < minCellId) minCellId = cellId;
		}

		if (minCellId > spanwiseMaxCellId && leftNeckSide < neckLen)
		{
			leftNeckSide = neckLen;
			leftNeckSection->DeepCopy(region);
		}
		if (maxCellId < spanwiseMinCellId && rightNeckSide < neckLen)
		{
			rightNeckSide = neckLen;
			rightNeckSection->DeepCopy(region);
		}
	}
	regions3.clear();

	if (leftNeckSide > 0.0 && rightNeckSide > 0.0)
	{
		double neck1Bounds[6], neck2Bounds[6];
		leftNeckSection->GetBounds(neck1Bounds);
		rightNeckSection->GetBounds(neck2Bounds);

		if (neck1Bounds[3] < neck2Bounds[3])
		{
			std::swap(leftNeckSection, rightNeckSection);
		}
		leftNeckSection->GetBounds(neck1Bounds);
		rightNeckSection->GetBounds(neck2Bounds);

		if (spBounds[5] - neck1Bounds[5] < 0) return false;
		if (spBounds[5] - neck2Bounds[5] < 0) return false;

		vtkDataArray* leftNeckVorticity = leftNeckSection->GetPointData()->GetArray("vorticity");
		vtkDataArray* rightNeckVorticity = rightNeckSection->GetPointData()->GetArray("vorticity");
		float leftNeckVorticityZAvg = 0.0, rightNeckVorticityZAvg = 0.0;
		for (int i = 0; i < leftNeckVorticity->GetNumberOfTuples(); i++) {
			leftNeckVorticityZAvg += leftNeckVorticity->GetTuple(i)[2];
		}
		leftNeckVorticityZAvg /= leftNeckVorticity->GetNumberOfTuples();

		for (int i = 0; i < rightNeckVorticity->GetNumberOfTuples(); i++) {
			rightNeckVorticityZAvg += rightNeckVorticity->GetTuple(i)[2];
		}
		rightNeckVorticityZAvg /= rightNeckVorticity->GetNumberOfTuples();

		if (leftNeckVorticityZAvg > 0) return false;
		if (rightNeckVorticityZAvg < 0) return false;

		if (numLegs == 2 && behindLegs == 2 && belowLegs == 2)
		{
			type = 1;
		}
		else if (numLegs == 1)
		{
			if (std::abs(neck1Bounds[3] - legBounds[3]) < std::abs(neck2Bounds[3] - legBounds[3])) {
				if (neck1Bounds[5] - legBounds[5] > 0 && neck1Bounds[1] - legBounds[1] < 0) {
					return false;
				}
			}
			else {
				if (neck2Bounds[5] - legBounds[5] > 0 && neck2Bounds[1] - legBounds[1] < 0) {
					return false;
				}
			}
			type = 4;
		}
		else if (numLegs == 0)
		{
			type = 5;
		}
	}
	else if (leftNeckSide > 0.0 || rightNeckSide > 0.0)
	{
		vtkSmartPointer<vtkUnstructuredGrid> neckSection = (leftNeckSide > 0.0) ? leftNeckSection : rightNeckSection;
		double neckBounds[6];
		neckSection->GetBounds(neckBounds);

		if (spBounds[5] - neckBounds[5] < 0) return false;

		vtkDataArray* neckVorticity = neckSection->GetPointData()->GetArray("vorticity");
		float neckVorticityZAvg = 0.0;
		for (int i = 0; i < neckVorticity->GetNumberOfTuples(); i++) {
			neckVorticityZAvg += neckVorticity->GetTuple(i)[2];
		}
		neckVorticityZAvg /= neckVorticity->GetNumberOfTuples();

		if ((neckVorticityZAvg > 0 && spBounds[3] - neckBounds[3] < 0)) return false;
		if ((neckVorticityZAvg < 0 && spBounds[3] - neckBounds[3] > 0)) return false;

		if (numLegs == 2 && behindLegs == 2 && belowLegs == 2)
		{
			if (std::abs(st1Bounds[3] - neckBounds[3]) < std::abs(st2Bounds[3] - neckBounds[3])) {
				if (neckBounds[5] - st1Bounds[5] > 0 && neckBounds[1] - st1Bounds[1] < 0) {
					return false;
				}
			}
			else {
				if (neckBounds[5] - st2Bounds[5] > 0 && neckBounds[1] - st2Bounds[1] < 0) {
					return false;
				}
			}
			type = 2;
		}
		else
		{
			return false;
		}
	}
	else
	{
		return false;
	}

	return true;
}

bool checkSegment(vtkPolyData* skel)
{
	vtkNew<vtkIntArray> cellIdsArray;
	cellIdsArray->SetNumberOfComponents(1);
	cellIdsArray->SetNumberOfTuples(skel->GetNumberOfCells());
	cellIdsArray->SetName("cellIds");
	for (int i = 0; i < skel->GetNumberOfCells(); i++) {
		cellIdsArray->SetTuple1(i, i);
	}
	skel->GetCellData()->AddArray(cellIdsArray);

	vtkNew<vtkUnsignedCharArray> cellDirArray;
	cellDirArray->SetNumberOfComponents(1);
	cellDirArray->SetNumberOfTuples(skel->GetNumberOfCells());
	cellDirArray->SetName("cellDir");

	vtkNew<vtkIdList> cellPts;
	double pt1[3], pt2[3], currVec[3];
	double i_unit[3] = { 1.0, 0.0, 0.0 };
	double j_unit[3] = { 0.0, 1.0, 0.0 };
	double k_unit[3] = { 0.0, 0.0, 1.0 };
	float xDir, yDir, zDir;
	int numY = 0, numZ = 0;

	for (vtkIdType cellId = 0; cellId < skel->GetNumberOfCells(); cellId++) {
		skel->GetCellPoints(cellId, cellPts);
		skel->GetPoint(cellPts->GetId(0), pt1);
		skel->GetPoint(cellPts->GetId(1), pt2);

		currVec[0] = pt2[0] - pt1[0];
		currVec[1] = pt2[1] - pt1[1];
		currVec[2] = pt2[2] - pt1[2];
		vtkMath::Normalize(currVec);

		xDir = std::abs(vtkMath::Dot(currVec, i_unit));
		yDir = std::abs(vtkMath::Dot(currVec, j_unit));
		zDir = std::abs(vtkMath::Dot(currVec, k_unit));

		if (yDir > xDir && yDir > zDir && yDir > 0.5)
		{
			cellDirArray->SetTuple1(cellId, 1);
			numY++;
		}
		else if (zDir > xDir && zDir > yDir && zDir > 0.5)
		{
			cellDirArray->SetTuple1(cellId, 2);
			numZ++;
		}
		else if (xDir > yDir && xDir > zDir && xDir > 0.5)
		{
			cellDirArray->SetTuple1(cellId, 0);
		}
		else
		{
			cellDirArray->SetTuple1(cellId, 3);
		}
	}

	if (numY == 0 || numZ == 0) {
		return false;
	}
	skel->GetCellData()->AddArray(cellDirArray);
	skel->GetCellData()->SetActiveScalars(cellDirArray->GetName());
	return true;
}

void buildAdjacencyList(vtkPolyData* polyData,
	std::unordered_map<vtkIdType, std::vector<vtkIdType>>& adjacency)
{
	for (vtkIdType i = 0; i < polyData->GetNumberOfCells(); ++i) {
		vtkCell* cell = polyData->GetCell(i);
		if (cell->GetCellType() == VTK_LINE) {
			vtkIdType p0 = cell->GetPointId(0);
			vtkIdType p1 = cell->GetPointId(1);
			adjacency[p0].push_back(p1);
			adjacency[p1].push_back(p0);
		}
	}
}

void dfsAllPaths(
	vtkIdType current,
	vtkIdType end,
	const std::unordered_map<vtkIdType, std::vector<vtkIdType>>& graph,
	std::unordered_set<vtkIdType>& visited,
	std::vector<vtkIdType>& currentPath,
	std::vector<std::vector<vtkIdType>>& allPaths)
{
	if (allPaths.size() >= 256) return;

	visited.insert(current);
	currentPath.push_back(current);

	if (current == end) {
		allPaths.push_back(currentPath);
	}
	else {
		auto it = graph.find(current);
		if (it != graph.end()) {
			for (vtkIdType neighbor : it->second) {
				if (visited.find(neighbor) == visited.end()) {
					dfsAllPaths(neighbor, end, graph, visited, currentPath, allPaths);
				}
			}
		}
	}

	currentPath.pop_back();
	visited.erase(current);
}

void buildLinesFromPath(
	const std::vector<vtkIdType>& path,
	vtkPolyData* inputPoints,
	vtkSmartPointer<vtkPolyData> polyData)
{
	vtkNew<vtkPoints> newPoints;
	vtkNew<vtkCellArray> lines;
	vtkNew<vtkPointData> pointData;
	vtkNew<vtkCellData> cellData;

	vtkPointData* inputPointData = inputPoints->GetPointData();
	int numPointArrays = inputPointData->GetNumberOfArrays();
	std::vector<vtkSmartPointer<vtkDataArray>> copiedPointArrays(numPointArrays);

	for (int i = 0; i < numPointArrays; ++i)
	{
		vtkDataArray* inputArray = inputPointData->GetArray(i);
		if (inputArray)
		{
			auto newArray = vtkSmartPointer<vtkDataArray>::Take(inputArray->NewInstance());
			newArray->SetName(inputArray->GetName());
			newArray->SetNumberOfComponents(inputArray->GetNumberOfComponents());
			newArray->SetNumberOfTuples(path.size());
			copiedPointArrays[i] = newArray;
			pointData->AddArray(newArray);
		}
	}

	vtkCellData* inputCellData = inputPoints->GetCellData();
	int numCellArrays = inputCellData->GetNumberOfArrays();
	std::vector<vtkSmartPointer<vtkDataArray>> copiedCellArrays(numCellArrays);

	vtkIdType numSegments = static_cast<vtkIdType>(path.size()) - 1;
	for (int i = 0; i < numCellArrays; ++i)
	{
		vtkDataArray* inputArray = inputCellData->GetArray(i);
		if (inputArray)
		{
			auto newArray = vtkSmartPointer<vtkDataArray>::Take(inputArray->NewInstance());
			newArray->SetName(inputArray->GetName());
			newArray->SetNumberOfComponents(inputArray->GetNumberOfComponents());
			newArray->SetNumberOfTuples(numSegments);
			copiedCellArrays[i] = newArray;
			cellData->AddArray(newArray);
		}
	}

	for (vtkIdType i = 0; i < static_cast<vtkIdType>(path.size()); ++i)
	{
		double pt[3];
		vtkIdType originalId = path[i];
		inputPoints->GetPoint(originalId, pt);
		newPoints->InsertNextPoint(pt);

		for (int j = 0; j < numPointArrays; ++j)
		{
			if (copiedPointArrays[j])
			{
				copiedPointArrays[j]->SetTuple(i, inputPointData->GetArray(j)->GetTuple(originalId));
			}
		}
	}

	vtkNew<vtkIdList> cellIds0;
	vtkNew<vtkIdList> cellPts;
	for (vtkIdType i = 0; i < numSegments; ++i)
	{
		vtkIdType origId0 = path[i];
		vtkIdType origId1 = path[i + 1];

		vtkNew<vtkLine> line;
		line->GetPointIds()->SetId(0, i);
		line->GetPointIds()->SetId(1, i + 1);
		lines->InsertNextCell(line);

		inputPoints->GetPointCells(origId0, cellIds0);

		vtkIdType sourceCellId = -1;
		for (vtkIdType c0 = 0; c0 < cellIds0->GetNumberOfIds(); ++c0)
		{
			vtkIdType cid = cellIds0->GetId(c0);
			inputPoints->GetCellPoints(cid, cellPts);
			bool has0 = false, has1 = false;
			for (vtkIdType k = 0; k < cellPts->GetNumberOfIds(); ++k)
			{
				vtkIdType pid = cellPts->GetId(k);
				if (pid == origId0) has0 = true;
				if (pid == origId1) has1 = true;
			}
			if (has0 && has1)
			{
				sourceCellId = cid;
				break;
			}
		}

		if (sourceCellId >= 0)
		{
			for (int j = 0; j < numCellArrays; ++j)
			{
				if (copiedCellArrays[j])
				{
					copiedCellArrays[j]->SetTuple(i, inputCellData->GetArray(j)->GetTuple(sourceCellId));
				}
			}
		}
	}

	polyData->SetPoints(newPoints);
	polyData->SetLines(lines);
	polyData->GetPointData()->ShallowCopy(pointData);
	polyData->GetCellData()->ShallowCopy(cellData);
}

void AssignBranchIdsWithJunctionSplitting(vtkPolyData* input)
{
	vtkIdType numCells = input->GetNumberOfCells();

	std::unordered_map<vtkIdType, std::vector<vtkIdType>> pointToCells;
	vtkNew<vtkIdList> idList;
	for (vtkIdType cellId = 0; cellId < numCells; ++cellId)
	{
		input->GetCellPoints(cellId, idList);
		for (vtkIdType i = 0; i < idList->GetNumberOfIds(); ++i)
		{
			pointToCells[idList->GetId(i)].push_back(cellId);
		}
	}

	std::unordered_set<vtkIdType> junctionPoints;
	for (const auto& kv : pointToCells)
	{
		if (kv.second.size() > 2)
		{
			junctionPoints.insert(kv.first);
		}
	}

	std::vector<bool> visited(numCells, false);

	vtkNew<vtkIntArray> branchIds;
	branchIds->SetName("BranchIds");
	branchIds->SetNumberOfComponents(1);
	branchIds->SetNumberOfTuples(numCells);
	branchIds->FillComponent(0, -1);

	int currentBranchId = 0;
	vtkNew<vtkIdList> currIdList;

	for (vtkIdType cellId = 0; cellId < numCells; ++cellId)
	{
		if (visited[cellId]) continue;

		input->GetCellPoints(cellId, idList);
		vtkIdType p0 = idList->GetId(0);
		vtkIdType p1 = idList->GetId(1);

		for (int end = 0; end < 2; ++end)
		{
			vtkIdType startPoint = (end == 0) ? p0 : p1;
			if (junctionPoints.count(startPoint)) continue;

			std::queue<std::pair<vtkIdType, vtkIdType>> q;
			q.push({ cellId, startPoint });

			while (!q.empty())
			{
				auto front = q.front();
				vtkIdType currentCellId = front.first;
				vtkIdType fromPoint = front.second;
				q.pop();

				if (visited[currentCellId]) continue;

				visited[currentCellId] = true;
				branchIds->SetValue(currentCellId, currentBranchId);

				input->GetCellPoints(currentCellId, currIdList);
				vtkIdType pA = currIdList->GetId(0);
				vtkIdType pB = currIdList->GetId(1);
				vtkIdType nextPoint = (pA == fromPoint) ? pB : pA;

				if (junctionPoints.count(nextPoint)) continue;

				const auto& neighborCells = pointToCells[nextPoint];
				for (vtkIdType neighborCellId : neighborCells)
				{
					if (!visited[neighborCellId])
					{
						q.push({ neighborCellId, nextPoint });
					}
				}
			}

			currentBranchId++;
		}
	}

	input->GetCellData()->AddArray(branchIds);
}

void getCandidateSegments(vtkDataSet* dataset, vtkPolyData* triSkeleton, vtkPolyData* vortexLines,
	std::vector<vtkSmartPointer<vtkPolyData>>& candidateSegments)
{
	std::unordered_map<vtkIdType, std::vector<vtkIdType>> graph;
	buildAdjacencyList(triSkeleton, graph);

	vtkIdType minPtId = -1;
	vtkNew<vtkIdList> endPointIds;
	findEndPointsTriangle(triSkeleton, minPtId, endPointIds);

	AssignBranchIdsWithJunctionSplitting(triSkeleton);

	vtkNew<vtkStaticPointLocator> pointLocator;
	pointLocator->SetDataSet(dataset);
	pointLocator->BuildLocator();

	std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
	vtkNew<vtkGaussianKernel> kernel;
	kernel->SetKernelFootprintToNClosest();
	kernel->SetNumberOfPoints(32);

	vtkNew<vtkPointInterpolator> interpolator;
	interpolator->SetInputData(triSkeleton);
	interpolator->SetSourceData(dataset);
	interpolator->SetLocator(pointLocator);
	interpolator->SetKernel(kernel);
	interpolator->SetNullPointsStrategyToClosestPoint();
	interpolator->Update();
	triSkeleton->GetPointData()->DeepCopy(interpolator->GetPolyDataOutput()->GetPointData());
	std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
	interpolatorTime += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();

	vtkIdType startId, endId;
	for (int i = 0; i < endPointIds->GetNumberOfIds(); i++) {
		startId = endPointIds->GetId(i);
		for (int j = i + 1; j < endPointIds->GetNumberOfIds(); j++)
		{
			endId = endPointIds->GetId(j);

			std::vector<vtkIdType> currentPath;
			std::unordered_set<vtkIdType> visited;
			std::vector<std::vector<vtkIdType>> allPaths;
			dfsAllPaths(startId, endId, graph, visited, currentPath, allPaths);

			for (const std::vector<vtkIdType>& longestPath : allPaths) {
				auto longestSkel = vtkSmartPointer<vtkPolyData>::New();
				buildLinesFromPath(longestPath, triSkeleton, longestSkel);

				vtkNew<vtkTriangleFilter> triangleFilter;
				triangleFilter->SetInputData(longestSkel);
				triangleFilter->Update();

				if (triangleFilter->GetOutput()->GetNumberOfPoints() > 0 &&
					triangleFilter->GetOutput()->GetNumberOfCells() > 0) {

					longestSkel->DeepCopy(triangleFilter->GetOutput());

					if (!checkSegment(longestSkel)) {
						continue;
					}

					vtkNew<ttkGeometrySmoother> smooth;
					smooth->SetInputData(longestSkel);
					smooth->SetNumberOfIterations(5);
					smooth->Update();

					longestSkel->DeepCopy(smooth->GetOutput());
					candidateSegments.push_back(longestSkel);
				}
			}
		}
	}
}

bool getOverlappingRegions(vtkPolyData* streamlines,
	vtkSmartPointer<vtkUnstructuredGrid> jointRegions)
{
	vtkDataArray* regionIdsArray = DATASET->GetCellData()->GetArray("RegionIds");
	std::set<vtkIdType> uniqueRegionIds;

	vtkSMPThreadLocal<std::unordered_set<vtkIdType>> threadLocalSets;
	auto regionIdRange = vtk::DataArrayTupleRange<1>(regionIdsArray);

	vtkSMPTools::For(0, streamlines->GetNumberOfPoints(), [&](vtkIdType start, vtkIdType end) {
		auto& localSet = threadLocalSets.Local();
		double point[3];
		vtkNew<vtkGenericCell> localCell;
		double pcoords[3];
		double weights[8];

		for (vtkIdType j = start; j < end; ++j) {
			streamlines->GetPoint(j, point);

			vtkIdType cellId = CellLocator->FindCell(point, CellLocator->GetTolerance(),
				localCell, pcoords, weights);

			if (cellId >= 0) {
				vtkIdType regId = static_cast<vtkIdType>(regionIdRange[cellId][0]);
				if (regId >= 0) {
					localSet.insert(regId);
				}
			}
		}
		});

	for (auto it = threadLocalSets.begin(); it != threadLocalSets.end(); ++it) {
		uniqueRegionIds.insert(it->begin(), it->end());
	}

	if (uniqueRegionIds.empty()) {
		return false;
	}

	std::string segIdsString;
	for (vtkIdType uniqueRegionId : uniqueRegionIds) {
		segIdsString += std::to_string(uniqueRegionId) + ",";
	}
	if (regionStrings.count(segIdsString)) {
		return false;
	}
	regionStrings.insert(segIdsString);

	int countVisited = 0;
	int countTotal = static_cast<int>(uniqueRegionIds.size());
	for (vtkIdType regionId : uniqueRegionIds) {
		if (procesdRegions.count(regionId) > 0) {
			countVisited++;
		}
	}
	if ((float)countVisited / (float)countTotal > 0.5f) {
		return false;
	}

	vtkSmartPointer<vtkUnstructuredGrid> builtGrid = buildGridFromRegions(uniqueRegionIds);
	if (!builtGrid || builtGrid->GetNumberOfCells() == 0)
	{
		return false;
	}

	jointRegions->DeepCopy(builtGrid);
	return true;
}

bool checkRegionIdSkel(vtkPolyData* skel, std::unordered_map<int, std::unordered_set<int>>& segToSkelMap, vtkIdType& regionId)
{
	vtkDataArray* branchIds = skel->GetCellData()->GetArray("BranchIds");
	for (vtkIdType i = 0; i < skel->GetNumberOfCells(); ++i)
	{
		int branchId = static_cast<int>(branchIds->GetTuple1(i));
		auto it = segToSkelMap.find(branchId);
		if (it == segToSkelMap.end()) continue;
		if (it->second.count(static_cast<int>(regionId)) > 0) {
			return true;
		}
	}
	return false;
}

void getOverlappingRegionsSkel(vtkPolyData* skel, vtkSmartPointer<vtkUnstructuredGrid> skelRegions,
	vtkSmartPointer<vtkUnstructuredGrid> jointRegions, std::set<vtkIdType>& uniqueRegionIds,
	std::unordered_map<int, std::unordered_set<int>>& segToSkelMap)
{
	vtkDataArray* branchIds = skel->GetCellData()->GetArray("BranchIds");
	for (int i = 0; i < skel->GetNumberOfCells(); ++i)
	{
		int branchId = static_cast<int>(branchIds->GetTuple1(i));
		auto it = segToSkelMap.find(branchId);
		if (it == segToSkelMap.end()) continue;
		for (int j : it->second) {
			uniqueRegionIds.insert(j);
		}
	}

	vtkNew<vtkAppendFilter> append;
	append->MergePointsOn();
	for (int regionId : uniqueRegionIds)
	{
		vtkNew<vtkThreshold> regThreshold;
		regThreshold->SetInputData(jointRegions);
		regThreshold->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "SegmentIds");
		regThreshold->SetLowerThreshold(regionId);
		regThreshold->SetUpperThreshold(regionId);
		regThreshold->Update();
		append->AddInputData(regThreshold->GetOutput());
	}
	append->Update();

	vtkNew<vtkConnectivityFilter> isoConnFil;
	isoConnFil->SetInputData(append->GetOutput());
	isoConnFil->SetExtractionModeToLargestRegion();
	isoConnFil->ColorRegionsOff();
	isoConnFil->Update();

	skelRegions->DeepCopy(isoConnFil->GetOutput());

	uniqueRegionIds.clear();
	vtkDataArray* regionIds = skelRegions->GetCellData()->GetArray("RegionIds");
	for (int i = 0; i < regionIds->GetNumberOfTuples(); ++i) {
		uniqueRegionIds.insert(static_cast<vtkIdType>(regionIds->GetTuple1(i)));
	}
}

void labelSurfaceParts(vtkPolyData* skeleton, vtkPolyData* surface)
{
	vtkNew<vtkStaticCellLocator> cellLocator;
	cellLocator->SetDataSet(skeleton);
	cellLocator->BuildLocator();

	vtkNew<vtkCellCenters> cellCenters;
	cellCenters->SetInputData(surface);
	cellCenters->Update();
	vtkPolyData* centers = cellCenters->GetOutput();

	vtkNew<vtkUnsignedCharArray> surfaceCellDirArray;
	surfaceCellDirArray->SetNumberOfComponents(1);
	surfaceCellDirArray->SetNumberOfTuples(surface->GetNumberOfCells());
	surfaceCellDirArray->SetName("VortexParts");

	vtkDataArray* skelCellDirArr = skeleton->GetCellData()->GetArray("cellDir");
	for (int i = 0; i < surface->GetNumberOfCells(); i++)
	{
		double pt[3];
		centers->GetPoint(i, pt);
		double closestPoint[3];
		vtkIdType cellId;
		int subId;
		double dist2;
		cellLocator->FindClosestPoint(pt, closestPoint, cellId, subId, dist2);
		surfaceCellDirArray->SetTuple1(i, skelCellDirArr->GetTuple1(cellId));
	}
	surface->GetCellData()->AddArray(surfaceCellDirArray);
}

void labelRegionParts(vtkPolyData* skeleton, vtkUnstructuredGrid* region)
{
	vtkNew<vtkStaticCellLocator> cellLocator;
	cellLocator->SetDataSet(skeleton);
	cellLocator->BuildLocator();

	vtkNew<vtkUnsignedCharArray> regionPointDirArray;
	regionPointDirArray->SetNumberOfComponents(1);
	regionPointDirArray->SetNumberOfTuples(region->GetNumberOfPoints());
	regionPointDirArray->SetName("VortexParts");

	vtkDataArray* skelCellDirArr = skeleton->GetCellData()->GetArray("cellDir");
	for (int i = 0; i < region->GetNumberOfPoints(); i++)
	{
		double pt[3];
		region->GetPoint(i, pt);
		double closestPoint[3];
		vtkIdType cellId;
		int subId;
		double dist2;
		cellLocator->FindClosestPoint(pt, closestPoint, cellId, subId, dist2);
		regionPointDirArray->SetTuple1(i, skelCellDirArr->GetTuple1(cellId));
	}
	region->GetPointData()->AddArray(regionPointDirArray);
}

double ComputeBoundingBoxOverlap(const double boundsA[6], const double boundsB[6])
{
	double xOverlap = std::max(0.0, std::min(boundsA[1], boundsB[1]) - std::max(boundsA[0], boundsB[0]));
	double yOverlap = std::max(0.0, std::min(boundsA[3], boundsB[3]) - std::max(boundsA[2], boundsB[2]));
	double zOverlap = std::max(0.0, std::min(boundsA[5], boundsB[5]) - std::max(boundsA[4], boundsB[4]));

	double overlapVolume = xOverlap * yOverlap * zOverlap;
	if (overlapVolume <= 0.0) return 0.0;

	double volA = (boundsA[1] - boundsA[0]) * (boundsA[3] - boundsA[2]) * (boundsA[5] - boundsA[4]);
	double volB = (boundsB[1] - boundsB[0]) * (boundsB[3] - boundsB[2]) * (boundsB[5] - boundsB[4]);

	if (volA <= 0.0 || volB <= 0.0) return 0.0;

	double unionVolume = volA + volB - overlapVolume;
	return overlapVolume / unionVolume;
}

float getNearestBoundingBox(const double boundsA[6], const double boundsB[6])
{
	float boundsACenter[3] = {
		static_cast<float>((boundsA[0] + boundsA[1]) / 2),
		static_cast<float>((boundsA[2] + boundsA[3]) / 2),
		static_cast<float>((boundsA[4] + boundsA[5]) / 2)
	};
	float boundsBCenter[3] = {
		static_cast<float>((boundsB[0] + boundsB[1]) / 2),
		static_cast<float>((boundsB[2] + boundsB[3]) / 2),
		static_cast<float>((boundsB[4] + boundsB[5]) / 2)
	};
	return vtkMath::Distance2BetweenPoints(boundsACenter, boundsBCenter);
}

void findClosestBranches(vtkUnstructuredGrid* jointRegions, vtkPolyData* skeleton,
	std::unordered_map<int, std::unordered_set<int>>& segToSkelMap,
	std::unordered_map<int, std::unordered_set<int>>& regToSkelMap)
{
	vtkNew<vtkStaticCellLocator> locator;
	locator->SetDataSet(skeleton);
	locator->BuildLocator();

	vtkDataArray* branchIdsAr = skeleton->GetCellData()->GetArray("BranchIds");
	vtkDataArray* segmentIdsAr = jointRegions->GetCellData()->GetArray("SegmentIds");
	vtkDataArray* regionIdsAr = jointRegions->GetCellData()->GetArray("RegionIds");

	vtkNew<vtkCellCenters> cellCenters;
	cellCenters->SetInputData(jointRegions);
	cellCenters->Update();
	vtkPolyData* input = cellCenters->GetOutput();

	vtkIdType numPoints = input->GetNumberOfPoints();

	for (vtkIdType i = 0; i < numPoints; ++i) {
		double queryPt[3];
		double closestPt[3];
		vtkIdType cellId;
		int subId;
		double dist2;

		input->GetPoint(i, queryPt);
		locator->FindClosestPoint(queryPt, closestPt, cellId, subId, dist2);

		int branchId = static_cast<int>(branchIdsAr->GetTuple1(cellId));
		if (segmentIdsAr) {
			segToSkelMap[branchId].insert(static_cast<int>(segmentIdsAr->GetTuple1(i)));
		}
		if (regionIdsAr) {
			regToSkelMap[branchId].insert(static_cast<int>(regionIdsAr->GetTuple1(i)));
		}
	}
}

void writeVortexInfo(vtkDataSet* vortexRegions, vtkDataSet* skeleton,
	vtkPolyData* surface, vtkIdType& regionId, int& vortexType)
{
	vtkIdType headType = 1;

	vtkNew<vtkThreshold> skelthreshold;
	skelthreshold->SetInputData(skeleton);
	skelthreshold->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "cellDir");
	skelthreshold->SetLowerThreshold(headType);
	skelthreshold->SetUpperThreshold(headType);
	skelthreshold->Update();
	skelthreshold->GetOutput()->GetCellData()->RemoveArray("RegionId");
	skelthreshold->GetOutput()->GetPointData()->RemoveArray("RegionId");

	vtkNew<vtkConnectivityFilter> connSkelFilter;
	connSkelFilter->SetInputData(skelthreshold->GetOutput());
	connSkelFilter->SetExtractionModeToAllRegions();
	connSkelFilter->ColorRegionsOn();
	connSkelFilter->Update();

	vtkNew<vtkUnstructuredGrid> skelHead;
	float zMax = skeleton->GetBounds()[4];
	double bounds[6];
	for (int i = 0; i < connSkelFilter->GetNumberOfExtractedRegions(); i++)
	{
		vtkNew<vtkThreshold> threshold;
		threshold->SetInputData(connSkelFilter->GetOutput());
		threshold->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "RegionId");
		threshold->SetLowerThreshold(i);
		threshold->SetUpperThreshold(i);
		threshold->Update();

		threshold->GetOutput()->GetBounds(bounds);

		if (bounds[5] > zMax)
		{
			zMax = bounds[5];
			skelHead->DeepCopy(threshold->GetOutput());
		}
	}

	vtkNew<vtkIntArray> regionPointIdsArray;
	regionPointIdsArray->SetNumberOfComponents(1);
	regionPointIdsArray->SetNumberOfTuples(vortexRegions->GetNumberOfPoints());
	regionPointIdsArray->SetName("VortexPointIds");
	for (int i = 0; i < vortexRegions->GetNumberOfPoints(); ++i) {
		regionPointIdsArray->SetTuple1(i, i);
	}
	vortexRegions->GetPointData()->AddArray(regionPointIdsArray);

	vtkNew<vtkUnsignedCharArray> regionVortexPartsArray;
	regionVortexPartsArray->SetNumberOfComponents(1);
	regionVortexPartsArray->SetNumberOfTuples(vortexRegions->GetNumberOfPoints());
	regionVortexPartsArray->SetName("HeadPart");
	regionVortexPartsArray->Fill(0);

	vtkDataArray* regionIdsArray = vortexRegions->GetCellData()->GetArray("RegionIds");
	std::unordered_set<int> uniqueRegionIds;
	for (int i = 0; i < vortexRegions->GetNumberOfCells(); ++i) {
		uniqueRegionIds.insert(static_cast<int>(regionIdsArray->GetTuple1(i)));
	}

	vtkNew<vtkAppendFilter> appendFilter;
	appendFilter->MergePointsOn();
	for (int regId : uniqueRegionIds) {
		vtkNew<vtkThreshold> threshold;
		threshold->SetInputData(vortexRegions);
		threshold->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "RegionIds");
		threshold->SetLowerThreshold(regId);
		threshold->SetUpperThreshold(regId);
		threshold->Update();
		vtkDataSet* regionData = threshold->GetOutput();

		vtkDataArray* vorticityArray = regionData->GetPointData()->GetArray("vorticity");
		vtkDataArray* oyfArray = regionData->GetPointData()->GetArray("oyf");
		vtkDataArray* lambda2Array = regionData->GetPointData()->GetArray("lambda2");

		float vorticityXAvg = 0.0, vorticityYAvg = 0.0, vorticityZAvg = 0.0;
		float oyfAvg = 0.0, avglambda2 = 0.0;
		for (int j = 0; j < regionData->GetNumberOfPoints(); ++j) {
			double vorticity[3];
			vorticityArray->GetTuple(j, vorticity);
			vtkMath::Normalize(vorticity);
			vorticityXAvg += vorticity[0];
			vorticityYAvg += vorticity[1];
			vorticityZAvg += vorticity[2];
			oyfAvg += oyfArray->GetTuple1(j);
			avglambda2 += lambda2Array->GetTuple1(j);
		}

		vorticityXAvg /= regionData->GetNumberOfPoints();
		vorticityYAvg /= regionData->GetNumberOfPoints();
		vorticityZAvg /= regionData->GetNumberOfPoints();
		oyfAvg /= regionData->GetNumberOfPoints();
		avglambda2 /= regionData->GetNumberOfPoints();

		if (oyfAvg > 0 && avglambda2 < 0 && vorticityYAvg > vorticityXAvg && vorticityYAvg > vorticityZAvg) {
			appendFilter->AddInputData(regionData);
		}
	}
	appendFilter->Update();
	vtkDataSet* heads = appendFilter->GetOutput();

	vtkNew<vtkThreshold> threshold1;
	if (heads->GetNumberOfCells() == 0) {
		threshold1->SetInputData(vortexRegions);
		threshold1->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_POINTS, "VortexParts");
		threshold1->SetLowerThreshold(headType);
		threshold1->SetUpperThreshold(headType);
		threshold1->Update();
		heads = threshold1->GetOutput();
	}

	vtkNew<vtkConnectivityFilter> connFilter;
	connFilter->SetInputData(heads);
	connFilter->SetExtractionModeToAllRegions();
	connFilter->ColorRegionsOn();
	connFilter->Update();

	double skelHeadBounds[6];
	skelHead->GetBounds(skelHeadBounds);

	std::unordered_map<int, float> totalDistances;
	std::unordered_map<int, float> nearestDistances;
	for (int i = 0; i < connFilter->GetNumberOfExtractedRegions(); ++i) {
		vtkNew<vtkThreshold> regionThreshold;
		regionThreshold->SetInputData(connFilter->GetOutput());
		regionThreshold->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "RegionId");
		regionThreshold->SetLowerThreshold(i);
		regionThreshold->SetUpperThreshold(i);
		regionThreshold->Update();

		vtkDataSet* headCandidate = regionThreshold->GetOutput();
		double headCandidateBounds[6];
		headCandidate->GetBounds(headCandidateBounds);

		totalDistances[i] = ComputeBoundingBoxOverlap(skelHeadBounds, headCandidateBounds);
		nearestDistances[i] = getNearestBoundingBox(skelHeadBounds, headCandidateBounds);
	}

	vtkIdType minHeadId = -1;
	float minHeadDist = 0;
	for (const auto& pair : totalDistances) {
		if (pair.second > minHeadDist) {
			minHeadDist = pair.second;
			minHeadId = pair.first;
		}
	}

	if (minHeadDist == -1) {
		minHeadDist = vortexRegions->GetLength();
		for (const auto& pair : nearestDistances) {
			if (pair.second < minHeadDist) {
				minHeadDist = pair.second;
				minHeadId = pair.first;
			}
		}
	}

	vtkNew<vtkThreshold> threshold2;
	if (minHeadId == -1) {
		threshold2->SetInputData(vortexRegions);
		threshold2->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_POINTS, "VortexParts");
		threshold2->SetLowerThreshold(headType);
		threshold2->SetUpperThreshold(headType);
		threshold2->Update();
	}
	else {
		threshold2->SetInputData(connFilter->GetOutput());
		threshold2->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "RegionId");
		threshold2->SetLowerThreshold(minHeadId);
		threshold2->SetUpperThreshold(minHeadId);
		threshold2->Update();
	}
	vtkDataSet* head = threshold2->GetOutput();

	if (head == nullptr) {
		std::cout << " No head found!";
		return;
	}

	vtkDataArray* headPointIdsArray = head->GetPointData()->GetArray("VortexPointIds");
	vtkDataArray* lambda2Arr = head->GetPointData()->GetArray("lambda2");

	float sumX = 0, sumY = 0, sumZ = 0;
	float lambda2Sum = 0;

	for (int i = 0; i < head->GetNumberOfPoints(); ++i) {
		int headPointId = static_cast<int>(headPointIdsArray->GetTuple1(i));
		regionVortexPartsArray->SetTuple1(headPointId, 1);
		float lambda2Val = std::abs(lambda2Arr->GetTuple1(i));
		lambda2Sum += lambda2Val;
		double pt[3];
		head->GetPoint(i, pt);
		sumX += pt[0] * lambda2Val;
		sumY += pt[1] * lambda2Val;
		sumZ += pt[2] * lambda2Val;
	}

	sumX /= lambda2Sum;
	sumY /= lambda2Sum;
	sumZ /= lambda2Sum;

	vtkNew<vtkSelectEnclosedPoints> enclosedPoints;
	enclosedPoints->SetInputData(head);
	enclosedPoints->SetSurfaceData(surface);
	enclosedPoints->Update();

	vtkDataArray* selectedPoints =
		enclosedPoints->GetOutput()->GetPointData()->GetArray("SelectedPoints");

	double center[3] = { sumX, sumY, sumZ };
	float minDist = vortexRegions->GetLength();
	int minDistId = -1;
	for (int i = 0; i < head->GetNumberOfPoints(); ++i) {
		if (selectedPoints->GetTuple1(i) == 0) continue;
		double pt[3];
		head->GetPoint(i, pt);
		float dist = vtkMath::Distance2BetweenPoints(center, pt);
		if (dist < minDist) {
			minDist = dist;
			minDistId = i;
		}
	}

	if (minDistId == -1) {
		for (int i = 0; i < head->GetNumberOfPoints(); ++i) {
			double pt[3];
			head->GetPoint(i, pt);
			float dist = vtkMath::Distance2BetweenPoints(center, pt);
			if (dist < minDist) {
				minDist = dist;
				minDistId = i;
			}
		}
	}

	if (minDistId == -1) {
		std::cout << " No head found!";
		return;
	}

	head->GetPoint(minDistId, center);

	vortexRegions->GetPointData()->AddArray(regionVortexPartsArray);
	vortexRegions->GetPointData()->RemoveArray("VortexPointIds");

	logFile << regionId << "," << center[0] << "," << center[1] << "," << center[2] << "\n";

	double pt[3];
	for (int i = 0; i < vortexRegions->GetNumberOfPoints(); ++i)
	{
		vortexRegions->GetPoint(i, pt);
		int vortexPart = static_cast<int>(regionVortexPartsArray->GetTuple1(i));
		VortexInfoFile << pt[0] << "," << pt[1] << "," << pt[2] << ","
			<< regionId << "," << vortexPart << "\n";
	}

	vortexRegions->GetPointData()->RemoveArray("VortexParts");
}

void getManifoldRegion(vtkDataSet* dataset)
{
	vtkNew<vtkDataSetTriangleFilter> tetrahedralize;
	tetrahedralize->SetInputData(dataset);
	tetrahedralize->Update();

	vtkNew<ttkManifoldCheck> manCheck;
	manCheck->SetInputData(tetrahedralize->GetOutput());
	manCheck->Update();

	vtkNew<vtkThreshold> manThreshold;
	manThreshold->SetInputData(manCheck->GetOutput());
	manThreshold->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_CELLS, "VertexLinkComponentNumber");
	manThreshold->SetLowerThreshold(1);
	manThreshold->SetUpperThreshold(1);
	manThreshold->Update();

	vtkNew<vtkConnectivityFilter> connFilter;
	connFilter->SetInputData(manThreshold->GetOutput());
	connFilter->SetExtractionModeToLargestRegion();
	connFilter->ColorRegionsOff();
	connFilter->Update();

	dataset->DeepCopy(connFilter->GetOutput());

	dataset->GetCellData()->RemoveArray("VertexLinkComponentNumber");
	dataset->GetCellData()->RemoveArray("EdgeLinkComponentNumber");
	dataset->GetCellData()->RemoveArray("TriangleLinkComponentNumber");
	dataset->GetPointData()->RemoveArray("VertexLinkComponentNumber");
	dataset->GetPointData()->RemoveArray("EdgeLinkComponentNumber");
	dataset->GetPointData()->RemoveArray("TriangleLinkComponentNumber");
	dataset->Modified();
}

bool findAndJoinRegions(vtkPolyData* newSkeleton, vtkPolyData* newSurface, vtkPolyData* complete_surface_data,
	vtkPolyData* vortex_lines_data, vtkUnstructuredGrid* regions_data, vtkUnstructuredGrid* complete_regions_data,
	vtkPolyData* skeleton, vtkPolyData* isosurface_data, vtkIdType& regionId, int expectedType, int& counter)
{
	std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();

	std::set<vtkIdType> seedSet = { regionId };
	vtkSmartPointer<vtkUnstructuredGrid> source = buildGridFromRegions(seedSet);
	if (!source || source->GetNumberOfCells() == 0) {
		visitedRegions.insert(regionId);
		return false;
	}

	std::cout << "A";
	vtkSMPTools::SetBackend("STDThread");
	vtkNew<vtkStreamTracer> Streamers;
	Streamers->SetInputData(DATASET);
	Streamers->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_POINTS, "vorticity");
	Streamers->SetInterpolatorTypeToCellLocator();
	Streamers->SetIntegratorTypeToRungeKutta45();
	Streamers->SetIntegrationDirectionToBoth();
	Streamers->SetMaximumPropagation(DATASET_LENGTH);
	Streamers->SetComputeVorticity(0);
	Streamers->SetRotationScale(0);
	Streamers->SetSourceData(source);
	Streamers->Update();
	vtkPolyData* streamlines1 = Streamers->GetOutput();
	vtkSMPTools::SetBackend("Sequential");

	std::cout << "B";
	std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
	streamTracerTime += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();

	begin = std::chrono::steady_clock::now();
	vtkNew<vtkUnstructuredGrid> jointRegions;
	bool foundRegions = getOverlappingRegions(streamlines1, jointRegions);
	end = std::chrono::steady_clock::now();
	findCandidatesTime += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();
	std::cout << "C";

	if (!foundRegions)
	{
		visitedRegions.insert(regionId);
		return false;
	}

	vtkNew<vtkTriangleFilter> triangleFilter;
	triangleFilter->SetInputData(streamlines1);
	triangleFilter->Update();
	vtkPolyData* triStreamlines = triangleFilter->GetOutput();

	begin = std::chrono::steady_clock::now();
	vtkNew<vtkPolyData> surface;
	extractSurface(jointRegions, surface);
	std::cout << "D";
	vtkNew<vtkPolyData> isosurface;
	extractIsosurface(surface, isosurface);
	std::cout << "E";
	constructSurface(jointRegions, isosurface, surface);
	std::cout << "F";
	end = std::chrono::steady_clock::now();
	surfaceExtractionTime += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();

	begin = std::chrono::steady_clock::now();
	extractSkeleton(surface, skeleton);
	std::cout << "G";
	end = std::chrono::steady_clock::now();
	skelExtractionTime += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();

	if (skeleton->GetNumberOfCells() == 0 || skeleton->GetNumberOfPoints() == 0)
	{
		visitedRegions.insert(regionId);
		return false;
	}

	begin = std::chrono::steady_clock::now();
	std::vector<vtkSmartPointer<vtkPolyData>> candidateSegments;
	getCandidateSegments(jointRegions, skeleton, streamlines1, candidateSegments);
	std::cout << "H";
	if (candidateSegments.empty()) {
		visitedRegions.insert(regionId);
		return false;
	}

	std::unordered_map<int, std::unordered_set<int>> segToSkelMap;
	std::unordered_map<int, std::unordered_set<int>> regToSkelMap;
	findClosestBranches(jointRegions, skeleton, segToSkelMap, regToSkelMap);
	end = std::chrono::steady_clock::now();
	skelFindTime += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();
	std::cout << "I";

	bool foundHairpin = false;
	float lenA = 0.0f, maxLen = 0.0f;
	float consistA = 0.0f, maxConsist = 0.0f;
	float hausDist = 0.0f, minHausDist = 0.0f;
	bool foundHead = false;
	int finalType = -1;

	begin = std::chrono::steady_clock::now();
	for (const auto& candidateSkel : candidateSegments)
	{
		int type = -1;
		candidateSkel->Modified();
		consistA = checkVortexConsistency(candidateSkel);

		if (consistA < CONSISTENCY) continue;

		bool check = false;
		checkForHairpinType(candidateSkel, type);
		if (type == expectedType) {
			check = true;
		}
		else if (type >= 1) {
			foundHead = true;
		}

		if (check) {
			bool foundRegion = checkRegionIdSkel(candidateSkel, regToSkelMap, regionId);
			if (foundRegion) {
				foundHairpin = true;
				if (newSkeleton->GetNumberOfCells() == 0) {
					newSkeleton->DeepCopy(candidateSkel);
					newSkeleton->Modified();
					minHausDist = getHausDist(candidateSkel, triStreamlines);
					maxLen = getSkeletonLength(newSkeleton);
					maxConsist = consistA;
					finalType = type;
				}
				else {
					lenA = getSkeletonLength(candidateSkel);
					hausDist = getHausDist(candidateSkel, triStreamlines);
					if (lenA > maxLen) {
						newSkeleton->DeepCopy(candidateSkel);
						newSkeleton->Modified();
						maxConsist = consistA;
						minHausDist = hausDist;
						finalType = type;
						maxLen = lenA;
					}
				}
			}
		}
	}

	end = std::chrono::steady_clock::now();
	postProcessingTime += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();

	if (foundHairpin) {
		begin = std::chrono::steady_clock::now();

		for (const auto& candidateSkel : candidateSegments)
		{
			int type = -1;
			candidateSkel->Modified();
			consistA = checkVortexConsistency(candidateSkel);
			if (consistA < CONSISTENCY) continue;

			checkForHairpinType(candidateSkel, type);
			if (type > 0) {
				bool foundRegion = checkRegionIdSkel(candidateSkel, regToSkelMap, regionId);
				if (foundRegion) {
					hausDist = getHausDist(candidateSkel, triStreamlines);
					if (hausDist * 2 < minHausDist)
					{
						newSkeleton->DeepCopy(candidateSkel);
						minHausDist = hausDist;
						finalType = type;
					}
				}
			}
		}

		candidateSegments.clear();
		candidateSegments.shrink_to_fit();

		vtkNew<vtkUnstructuredGrid> skelRegions;
		std::set<vtkIdType> uniqueRegionIds;
		getOverlappingRegionsSkel(newSkeleton, skelRegions, jointRegions, uniqueRegionIds, segToSkelMap);

		if (uniqueRegionIds.size() <= 1 || uniqueRegionIds.count(regionId) == 0) {
			visitedRegions.insert(regionId);
			return false;
		}

		getManifoldRegion(skelRegions);
		getNewSurface(skelRegions, newSurface);

		if (newSurface->GetNumberOfPoints() == 0)
		{
			return false;
		}

		extractIsosurface(newSurface, isosurface);
		constructSurface(skelRegions, isosurface, newSurface);

		vtkSMPTools::SetBackend("STDThread");
		vtkNew<vtkStreamTracer> finaStreamers1;
		finaStreamers1->SetInputData(skelRegions);
		finaStreamers1->SetInputArrayToProcess(0, 0, 0, vtkDataObject::FIELD_ASSOCIATION_POINTS, "vorticity");
		finaStreamers1->SetInterpolatorTypeToCellLocator();
		finaStreamers1->SetIntegratorTypeToRungeKutta45();
		finaStreamers1->SetIntegrationDirectionToBoth();
		finaStreamers1->SetMaximumPropagation(skelRegions->GetLength());
		finaStreamers1->SetComputeVorticity(0);
		finaStreamers1->SetRotationScale(0);
		finaStreamers1->SetSourceData(source);
		finaStreamers1->Update();
		vtkPolyData* hairpinStreamlines = finaStreamers1->GetOutput();
		vtkSMPTools::SetBackend("Sequential");

		regions_data->DeepCopy(skelRegions);
		vortex_lines_data->DeepCopy(hairpinStreamlines);
		complete_regions_data->DeepCopy(jointRegions);
		complete_surface_data->DeepCopy(surface);
		isosurface_data->DeepCopy(isosurface);
		addTypeArray(newSkeleton, finalType);

		labelSurfaceParts(newSkeleton, newSurface);
		labelRegionParts(newSkeleton, regions_data);

		writeVortexInfo(regions_data, newSkeleton, newSurface, regionId, expectedType);
		std::cout << " Found hairpin vortex..." << finalType << std::endl;

		for (vtkIdType uniqueRegId : uniqueRegionIds) {
			procesdRegions.insert(uniqueRegId);
		}
		procesdHeads.insert(regionId);

		end = std::chrono::steady_clock::now();
		postProcessingTime += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();
		return true;
	}

	if (!foundHead) {
		visitedRegions.insert(regionId);
	}
	return false;
}

void addVortexIdArray(vtkDataSet* dataset, vtkIdType& id)
{
	vtkNew<vtkIntArray> vortexIdArray;
	vortexIdArray->SetNumberOfComponents(1);
	vortexIdArray->SetNumberOfTuples(dataset->GetNumberOfCells());
	vortexIdArray->SetName("VortexIds");
	vortexIdArray->Fill(static_cast<int>(id));
	dataset->GetCellData()->AddArray(vortexIdArray);
}

// Ensures consistent array schemas across appended datasets and prevents
// vtkAppendPolyData / vtkAppendFilter out-of-bounds CopyTuple errors
void prepareForAppend(vtkDataSet* ds, vtkIdType vortexId, bool keepPointArrays)
{
	if (!keepPointArrays) {
		while (ds->GetPointData()->GetNumberOfArrays() > 0) {
			ds->GetPointData()->RemoveArray(0);
		}
	}
	else {
		// Remove transient streamtracer/filter arrays that may differ across runs
		ds->GetPointData()->RemoveArray("Normals");
		ds->GetPointData()->RemoveArray("Rotation");
		ds->GetPointData()->RemoveArray("AngularVelocity");
		ds->GetPointData()->RemoveArray("IntegrationTime");
		ds->GetPointData()->RemoveArray("Vorticity");
		ds->GetPointData()->RemoveArray("RegionId");
	}

	ds->GetCellData()->RemoveArray("RegionId");
	ds->GetCellData()->RemoveArray("ReasonForTermination");
	ds->GetCellData()->RemoveArray("SeedIds");

	addVortexIdArray(ds, vortexId);
	ds->Squeeze();
}

int main(int argc, char* argv[])
{
	if (argc < 2)
	{
		std::cout << "Please specify the following arguments." << std::endl;
		std::cout << "1: input split regions file name." << std::endl;
		return EXIT_FAILURE;
	}
	else if (argc == 3) {
		CONSISTENCY = std::stof(argv[2]);
	}

	std::string baseName = argv[1];
	baseName.erase(baseName.length() - 4);

	logFile.open(baseName + "_HeadInfo.csv");
	logFile << "VortexId,X,Y,Z\n";

	VortexInfoFile.open(baseName + "_VortexInfo.csv");
	VortexInfoFile << "X,Y,Z,VortexId,VortexHead\n";

	vtkNew<vtkDataSetReader> dataReader;
	dataReader->SetFileName(argv[1]);
	dataReader->Update();
	DATASET = dataReader->GetOutput();
	DATASET_LENGTH = DATASET->GetLength();

	vtkPointSet* ps = vtkPointSet::SafeDownCast(DATASET);
	ps->EditableOff();

	std::cout << "Building static point locator..." << std::endl;
	vtkNew<vtkStaticPointLocator> staticPointLoc;
	staticPointLoc->SetDataSet(DATASET);
	staticPointLoc->BuildLocator();
	ps->SetPointLocator(staticPointLoc);
	PointLocator = staticPointLoc;

	std::cout << "Building static cell locator..." << std::endl;
	vtkNew<vtkStaticCellLocator> staticCellLoc;
	staticCellLoc->SetDataSet(DATASET);
	staticCellLoc->SetNumberOfCellsPerNode(24);
	staticCellLoc->BuildLocator();
	ps->SetCellLocator(staticCellLoc);
	CellLocator = staticCellLoc;

	DATASET->GetCellData()->SetActiveScalars("RegionIds");
	indexRegionCells();

	std::string isoFilename = baseName + "_Isosurfaces.vtk";
	vtkNew<vtkDataSetReader> surfaceReader;
	surfaceReader->SetFileName(isoFilename.c_str());
	surfaceReader->Update();
	ISOSURFACES = surfaceReader->GetOutput();

	vtkPointSet* isosurfaces_ps = vtkPointSet::SafeDownCast(ISOSURFACES);
	isosurfaces_ps->EditableOff();

	std::cout << "Building static surface cell locator..." << std::endl;
	vtkNew<vtkStaticCellLocator> staticIsoLoc;
	staticIsoLoc->SetDataSet(ISOSURFACES);
	staticIsoLoc->SetNumberOfCellsPerNode(24);
	staticIsoLoc->BuildLocator();
	isosurfaces_ps->SetCellLocator(staticIsoLoc);
	isosurfacesCellLocator = staticIsoLoc;

	indexContourCells();

	struct RegionMeta {
		vtkIdType id;
		double zMin;
		double zMax;
	};

	double lenLimit = DATASET_LENGTH;
	std::vector<RegionMeta> regionDatasets;
	regionDatasets.reserve(regionCellIdsMap.size());

	for (const auto& pair : regionCellIdsMap)
	{
		double regZMin = 0.0, regZMax = 0.0, regLen = 0.0;
		if (!inspectRegionCells(pair.second, regZMin, regZMax, regLen)) {
			continue;
		}
		if (regLen < lenLimit) {
			lenLimit = regLen;
		}
		regionDatasets.push_back({ pair.first, regZMin, regZMax });
	}

	std::sort(regionDatasets.begin(), regionDatasets.end(), [](const RegionMeta& a, const RegionMeta& b) {
		return a.zMax > b.zMax;
		});

	const double zMin = DATASET->GetBounds()[4];

	std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();

	vtkNew<vtkAppendPolyData> appendFilter;   // skeleton_data
	vtkNew<vtkAppendPolyData> appendFilter2;  // surface_data
	vtkNew<vtkAppendPolyData> appendFilter3;  // complete_surface_data
	vtkNew<vtkAppendFilter>   appendFilter4;  // regions_data (UnstructuredGrid)
	appendFilter4->MergePointsOff();
	vtkNew<vtkAppendFilter>   appendFilter5;  // complete_regions_data (UnstructuredGrid)
	appendFilter5->MergePointsOff();
	vtkNew<vtkAppendPolyData> appendFilter6;  // vortex_lines_data
	vtkNew<vtkAppendPolyData> appendFilter7;  // complete_skel_data
	vtkNew<vtkAppendPolyData> appendFilter8;  // isosurface_data

	auto runDetectionPass = [&](int expectedType) -> float {
		auto passBegin = std::chrono::steady_clock::now();
		int i = 0;
		for (const RegionMeta& meta : regionDatasets) {
			std::cout << i++ << "/" << regionDatasets.size() << " ";
			vtkIdType id = meta.id;

			if (procesdRegions.count(id) > 0 || id == -1 || std::abs(meta.zMin - zMin) <= lenLimit
				|| visitedRegions.count(id) > 0)
			{
				continue;
			}

			vtkNew<vtkPolyData> skeleton_data;
			vtkNew<vtkPolyData> surface_data;
			vtkNew<vtkPolyData> complete_surface_data;
			vtkNew<vtkPolyData> vortex_lines_data;
			vtkNew<vtkPolyData> complete_skel_data;
			vtkNew<vtkUnstructuredGrid> regions_data;
			vtkNew<vtkUnstructuredGrid> complete_regions_data;
			vtkNew<vtkPolyData> isosurface_data;

			bool isHairpin = findAndJoinRegions(skeleton_data, surface_data, complete_surface_data,
				vortex_lines_data, regions_data, complete_regions_data, complete_skel_data,
				isosurface_data, id, expectedType, i);
			std::cout << isHairpin << std::endl;

			if (!isHairpin || skeleton_data->GetNumberOfCells() == 0 || surface_data->GetNumberOfCells() == 0)
			{
				continue;
			}

			// Guard every appender against 0-cell/0-point inputs and mismatched array schemas
			if (skeleton_data->GetNumberOfPoints() > 0 && skeleton_data->GetNumberOfCells() > 0) {
				prepareForAppend(skeleton_data, id, true);
				appendFilter->AddInputData(skeleton_data);
			}
			if (surface_data->GetNumberOfPoints() > 0 && surface_data->GetNumberOfCells() > 0) {
				prepareForAppend(surface_data, id, false);
				appendFilter2->AddInputData(surface_data);
			}
			if (complete_surface_data->GetNumberOfPoints() > 0 && complete_surface_data->GetNumberOfCells() > 0) {
				prepareForAppend(complete_surface_data, id, false);
				appendFilter3->AddInputData(complete_surface_data);
			}
			if (regions_data->GetNumberOfPoints() > 0 && regions_data->GetNumberOfCells() > 0) {
				prepareForAppend(regions_data, id, true);
				appendFilter4->AddInputData(regions_data);
			}
			if (complete_regions_data->GetNumberOfPoints() > 0 && complete_regions_data->GetNumberOfCells() > 0) {
				prepareForAppend(complete_regions_data, id, true);
				appendFilter5->AddInputData(complete_regions_data);
			}
			if (vortex_lines_data->GetNumberOfPoints() > 0 && vortex_lines_data->GetNumberOfCells() > 0) {
				prepareForAppend(vortex_lines_data, id, false);
				appendFilter6->AddInputData(vortex_lines_data);
			}
			if (complete_skel_data->GetNumberOfPoints() > 0 && complete_skel_data->GetNumberOfCells() > 0) {
				prepareForAppend(complete_skel_data, id, false);
				appendFilter7->AddInputData(complete_skel_data);
			}
			if (isosurface_data->GetNumberOfPoints() > 0 && isosurface_data->GetNumberOfCells() > 0) {
				prepareForAppend(isosurface_data, id, false);
				appendFilter8->AddInputData(isosurface_data);
			}
		}
		auto passEnd = std::chrono::steady_clock::now();
		return std::chrono::duration_cast<std::chrono::milliseconds>(passEnd - passBegin).count();
		};

	float appendTime1 = runDetectionPass(1);
	regionStrings.clear();
	float appendTime2 = runDetectionPass(4);
	regionStrings.clear();
	float appendTime3 = runDetectionPass(2);
	regionStrings.clear();
	float appendTime5 = runDetectionPass(5);

	// Free input datasets, readers, and index maps before merging outputs
	regionCellIdsMap.clear();
	isosurfaceCellIdsMap.clear();
	CellLocator = nullptr;
	isosurfacesCellLocator = nullptr;
	PointLocator = nullptr;
	DATASET = nullptr;
	ISOSURFACES = nullptr;
	if (dataReader->GetOutput()) {
		dataReader->GetOutput()->ReleaseData();
	}
	if (surfaceReader->GetOutput()) {
		surfaceReader->GetOutput()->ReleaseData();
	}

	auto writeAndFree = [&](auto& appender, const std::string& suffix, bool stripRegionId) {
		if (appender->GetNumberOfInputConnections(0) == 0) return;
		appender->Update();
		vtkDataSet* out = appender->GetOutput();
		if (stripRegionId) {
			out->GetCellData()->RemoveArray("RegionId");
			out->GetPointData()->RemoveArray("RegionId");
		}
		vtkNew<vtkDataSetWriter> writer;
		writer->SetInputData(out);
		std::string outName = baseName + suffix;
		writer->SetFileName(outName.c_str());
		writer->SetFileTypeToBinary();
		writer->Write();

		appender->RemoveAllInputs();
		out->Initialize();
		};

	writeAndFree(appendFilter5, "_fullRegion.vtk", true);
	writeAndFree(appendFilter4, "_hairpinRegion.vtk", true);
	writeAndFree(appendFilter3, "_fullSurface.vtk", true);
	writeAndFree(appendFilter2, "_hairpinSurface.vtk", true);
	writeAndFree(appendFilter8, "_hairpinIsosurface.vtk", true);
	writeAndFree(appendFilter6, "_hairpinVortexlines.vtk", true);
	writeAndFree(appendFilter7, "_fullSkeleton.vtk", true);
	writeAndFree(appendFilter, "_hairpinSkeleton.vtk", false);

	std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
	std::cout << "Time difference = " << std::chrono::duration_cast<std::chrono::seconds>(end - begin).count() << "[s]" << std::endl;
	std::cout << "Time difference streamTracer = " << streamTracerTime / 1000 << "[s]" << std::endl;
	std::cout << "Time difference findCandidates = " << findCandidatesTime / 1000 << "[s]" << std::endl;
	std::cout << "Time difference surfaceExtraction = " << surfaceExtractionTime / 1000 << "[s]" << std::endl;
	std::cout << "Time difference skelExtraction = " << skelExtractionTime / 1000 << "[s]" << std::endl;
	std::cout << "Time difference skelFindTime = " << skelFindTime / 1000 << "[s]" << std::endl;
	std::cout << "================SkelFindTimeBreakdown===================" << std::endl;
	std::cout << "Time difference interpolatorTime = " << interpolatorTime / 1000 << "[s]" << std::endl;
	std::cout << "Time difference cleanTime = " << cleanTime / 1000 << "[s]" << std::endl;
	std::cout << "Time difference smoothFilterTime = " << smoothFilterTime / 1000 << "[s]" << std::endl;
	std::cout << "===================================" << std::endl;
	std::cout << "Time difference postProcessingTime = " << postProcessingTime / 1000 << "[s]" << std::endl;
	std::cout << "Time difference appendTime1 = " << appendTime1 / 1000 << "[s]" << std::endl;
	std::cout << "Time difference appendTime2 = " << appendTime2 / 1000 << "[s]" << std::endl;
	std::cout << "Time difference appendTime3 = " << appendTime3 / 1000 << "[s]" << std::endl;
	std::cout << "Time difference appendTime5 = " << appendTime5 / 1000 << "[s]" << std::endl;

	logFile.close();
	VortexInfoFile.close();

	return EXIT_SUCCESS;
}
