import raystation.v2025 as rs
from pathlib import Path
from datetime import datetime
import time
import shutil
import pydicom
from pynetdicom import AE
from pydicom.dataset import Dataset
import numpy as np
from scipy.interpolate import griddata

# Configuration

# Path to DICOM files storage
path = Path(r"C:\DICOMtemp")
# Machine serial number
serialNumber = "210236"
# DICOM connection settings
# Local AE title
localAEtitle = "RayStation_SCU"
# SunCheck AE title, IP and port
sunAEtitle = "SunNuclear_SCP"
sunIp = "192.168.X.X"
sunPort = 104

def getModulationFactor(beam):
    pt = []
    for cp in beam.ControlPointSequence:
        rawString = bytes(cp[0x300d, 0x10a7].value).decode('ascii')
        stringList = rawString.strip('\x00').split('\\')
        pt.extend([float(val) for val in stringList if val.strip()])
    ptarray = np.array(pt)
    return ptarray.max(0) / ptarray[ptarray>0].mean(0)
    
def getCouchSpeed(beam):
    cSpeed =[]
    for cp in beam.ControlPointSequence:
        index = cp.ControlPointIndex
        if index == 0:
            continue
        cSpeed.append(beam.ControlPointSequence[index-1].IsocenterPosition[2]-cp.IsocenterPosition[2])
    gPeroid = float(beam.get_private_item(0x300d, 0x40, "TOMO_HA_01").value)
    return 51 * np.array(cSpeed).mean(0) / gPeroid

def sendToSun(pathToSend):
    print("Preparing to send data", flush=True)
    filesToSend = pathToSend.glob("*.dcm")
    sopClasses = set()
    n = 0
    for file in filesToSend:
        header = pydicom.dcmread(file, stop_before_pixels=True)
        sopClasses.add(header.SOPClassUID)
        n = n + 1
    ae = AE(ae_title=localAEtitle)
    for sopClass in sopClasses:
        ae.add_requested_context(sopClass)
    connection = ae.associate(sunIp, sunPort, ae_title=sunAEtitle)
    print("Establishing connection", flush=True)
    if connection.is_established:
        filesToSend = pathToSend.glob("*.dcm")
        print("Sending files", flush=True)
        i = 1
        for file in filesToSend:
            print(f"Sending file {i} / {n}", end="", flush=True)
            dataset = pydicom.dcmread(file)
            status = connection.send_c_store(dataset)
            if status and status.Status == 0x0000:
                print(" DONE", flush=True)
                i = i + 1
                continue
            print(" ERROR", flush=True)
    connection.release()
    print("Releasing connection", flush=True)
    return

tic = time.perf_counter()
try:
    beam_set = rs.get_current("BeamSet")
except:
    print("No beam set is loaded.")
    quit()
if (beam_set.DeliveryTechnique != 'TomoHelical'):
    print("This is not Tomo Helical plan")
    quit()
machine_db = rs.get_current("MachineDB")
machineName = beam_set.MachineReference.MachineName
machine = machine_db.GetTreatmentMachine(machineName=machineName, lockMode=None)
if machine == None:
    print(f'Machine named {machineName} no exists in the machine database.')
    quit()
if beam_set and machine.CommissionTime != beam_set.MachineReference.CommissioningTime:
    print(f'Machine {machineName} is deprecated and cannot be accessed from scripting.')
    quit()

case = rs.get_current("Case")
plan = rs.get_current("Plan")
exportFolderName = "Export_" + datetime.now().strftime("%Y%m%d_%H%M%S")
exportPath = path / exportFolderName
exportPath.mkdir(parents=True, exist_ok=True)
case.ScriptableDicomExport(
    ExportFolderPath = str(exportPath), 
    Examinations = [beam_set.GetPlanningExamination().Name], 
    RtStructureSetsReferencedFromBeamSets = [beam_set.BeamSetIdentifier()], 
    BeamSets = [beam_set.BeamSetIdentifier()], 
    PhysicalBeamSetDoseForBeamSets = [beam_set.BeamSetIdentifier()]
)
jawConversionSeq = machine.TomoBeamQualities[0].BeamModels[0].BeamModel.JawConversions
jawConversion = []
for item in jawConversionSeq:
    jawConversion.extend([item.BackPosition, item.FrontPosition, item.BackFieldEdge, item.FrontFieldEdge])
jawConversionArray = np.array(jawConversion).reshape(-1,4)
jawPosition = jawConversionArray[:,:2]
backFieldEdge = jawConversionArray[:,2]
frontFieldEdge = jawConversionArray[:,3]

rpFilePath = next(exportPath.glob("RP*"))
print("Loading DICOM file for modyfication")
rpFile = pydicom.dcmread(rpFilePath)

print("Adding machine id")
rpFile.add_new([0x0018, 0x1000],'LO', machineName)
rpFile.BeamSequence[0].add_new([0x0018, 0x1000],'LO', machineName)

print("Adding modulation factor")
block = rpFile.private_block(0x300d, "TOMO_HA_01", create=True)
mf = getModulationFactor(rpFile.BeamSequence[0])
block.add_new(0x14, 'DS', mf)
print("Adding HELICAL attribiute")
block.add_new(0xa4, 'CS', "HELICAL")
print("Adding pitch")
pitch = plan.PlanOptimizations[0].OptimizationParameters.TreatmentSetupSettings[0].BeamSettings[0].TomoPropertiesPerBeam.PitchTomoHelical
rpFile.BeamSequence[0].add_new_private("TOMO_HA_01", 0x300d, 0x60, pitch, 'DS')
print("Loading jaws positions for control points")
iso = list(rpFile.BeamSequence[0].ControlPointSequence[0].IsocenterPosition)
beamJawPosition = []
for cp in rpFile.BeamSequence[0].ControlPointSequence:
    if "BeamLimitingDevicePositionSequence" in cp:
        cpJawPosition = list(cp.BeamLimitingDevicePositionSequence[1].LeafJawPositions)
        beamJawPosition.extend(cpJawPosition)
    else:
        break
beamJawPositionArray = 0.1 * np.array(beamJawPosition).reshape(-1,2)
print("Calculating field edges for control points")
beamBackFieldEdge = griddata(jawPosition, backFieldEdge, beamJawPositionArray, method='linear')
beamFrontFieldEdge = griddata(jawPosition, frontFieldEdge, beamJawPositionArray, method='linear')
print("Modyfing control points data")
for cp in rpFile.BeamSequence[0].ControlPointSequence:
    i = cp.ControlPointIndex
    offset = cp.TableTopLateralPosition
    newIso = [iso[0], iso[1], iso[2]-offset]
    cp.IsocenterPosition = newIso
    del cp.TableTopLateralPosition
    if (i==0):
        cp.TableTopLateralPosition = ""
    item = Dataset()
    dose = cp.CumulativeMetersetWeight
    item.add_new([0x300a, 0x010c], 'DS', dose)
    item.add_new([0x300c, 0x0051], 'IS', "1")
    cp.add_new([0x300c, 0x0050], 'SQ', [item])
    if "BeamLimitingDevicePositionSequence" in cp:
        cp.BeamLimitingDevicePositionSequence[1].LeafJawPositions = [10*beamFrontFieldEdge[i], 10*beamBackFieldEdge[i]]

print("Adding couch speed")
couchSpeed = getCouchSpeed(rpFile.BeamSequence[0])
rpFile.BeamSequence[0].add_new_private("TOMO_HA_01", 0x300d, 0x80, couchSpeed, 'DS')

print("Adding reference isocenter")
rpFile.add_new_private("TOMO_HA_01", 0x300d, 0xa9, iso, 'DS')

print("Adding data to Fraction Group Sequence")
item = Dataset()
if "DoseReferenceSequence" in rpFile:
    dose = rpFile.DoseReferenceSequence[0].TargetPrescriptionDose
else:
    dose = beam_set.Prescription.PrimaryPrescriptionDoseReference.DoseValue/100
item.add_new([0x300a, 0x0026], 'DS', dose)
item.add_new([0x300c, 0x0051], 'IS', "1")
rpFile.FractionGroupSequence[0].add_new([0x300c, 0x0050], 'SQ', [item])

print("Saving DICOM file")
rpFile.save_as(rpFilePath)

sendToSun(exportPath)

print("Cleaning")
shutil.rmtree(exportPath)
print("DONE")
toc = time.perf_counter()
print(f"Execution time: {toc - tic:.3f} s")
