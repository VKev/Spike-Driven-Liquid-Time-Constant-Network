# PowerShell script to download datasets on Windows
# Equivalent to download_datasets.sh for Windows systems

Write-Host "Starting dataset downloads..." -ForegroundColor Green

# Create data directory if it doesn't exist
if (-not (Test-Path "data")) {
    New-Item -ItemType Directory -Path "data" -Force
    Write-Host "Created data directory" -ForegroundColor Yellow
}

try {
    # Download and extract human activity data
    Write-Host "Downloading UCI HAR Dataset..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip" -OutFile "UCI_HAR_Dataset.zip"
    New-Item -ItemType Directory -Path "data/har" -Force
    Expand-Archive -Path "UCI_HAR_Dataset.zip" -DestinationPath "data/har" -Force
    Remove-Item "UCI_HAR_Dataset.zip"
    Write-Host "UCI HAR Dataset downloaded and extracted" -ForegroundColor Green

    # Download and extract gesture data
    Write-Host "Downloading Gesture Phase Dataset..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/00302/gesture_phase_dataset.zip" -OutFile "gesture_phase_dataset.zip"
    New-Item -ItemType Directory -Path "data/gesture" -Force
    Expand-Archive -Path "gesture_phase_dataset.zip" -DestinationPath "data/gesture" -Force
    Remove-Item "gesture_phase_dataset.zip"
    Write-Host "Gesture Phase Dataset downloaded and extracted" -ForegroundColor Green

    # Download and extract occupancy data
    Write-Host "Downloading Occupancy Dataset..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/00357/occupancy_data.zip" -OutFile "occupancy_data.zip"
    New-Item -ItemType Directory -Path "data/occupancy" -Force
    Expand-Archive -Path "occupancy_data.zip" -DestinationPath "data/occupancy" -Force
    Remove-Item "occupancy_data.zip"
    Write-Host "Occupancy Dataset downloaded and extracted" -ForegroundColor Green

    # Download traffic data (compressed)
    Write-Host "Downloading Traffic Dataset..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/00492/Metro_Interstate_Traffic_Volume.csv.gz" -OutFile "Metro_Interstate_Traffic_Volume.csv.gz"
    New-Item -ItemType Directory -Path "data/traffic" -Force
    
    # Try to extract .gz file using .NET compression (works on Windows 10+)
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $gzFile = [System.IO.File]::OpenRead("Metro_Interstate_Traffic_Volume.csv.gz")
        $gzStream = New-Object System.IO.Compression.GzipStream($gzFile, [System.IO.Compression.CompressionMode]::Decompress)
        $output = [System.IO.File]::Create("data/traffic/Metro_Interstate_Traffic_Volume.csv")
        $gzStream.CopyTo($output)
        $output.Close()
        $gzStream.Close()
        $gzFile.Close()
        Remove-Item "Metro_Interstate_Traffic_Volume.csv.gz"
        Write-Host "Traffic Dataset downloaded and extracted" -ForegroundColor Green
    }
    catch {
        Write-Host "WARNING: Traffic Dataset downloaded but could not extract .gz file automatically" -ForegroundColor Yellow
        Write-Host "  Please manually extract Metro_Interstate_Traffic_Volume.csv.gz to data/traffic/" -ForegroundColor Yellow
    }

    # Download ozone dataset
    Write-Host "Downloading Ozone Dataset..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/ozone/eighthr.data" -OutFile "eighthr.data"
    New-Item -ItemType Directory -Path "data/ozone" -Force
    Move-Item "eighthr.data" "data/ozone/"
    Write-Host "Ozone Dataset downloaded" -ForegroundColor Green

    # Download power consumption data
    Write-Host "Downloading Power Consumption Dataset..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip" -OutFile "household_power_consumption.zip"
    New-Item -ItemType Directory -Path "data/power" -Force
    Expand-Archive -Path "household_power_consumption.zip" -DestinationPath "data/power" -Force
    Remove-Item "household_power_consumption.zip"
    Write-Host "Power Consumption Dataset downloaded and extracted" -ForegroundColor Green

    # Download person activity data
    Write-Host "Downloading Person Activity Dataset..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/00196/ConfLongDemo_JSI.txt" -OutFile "ConfLongDemo_JSI.txt"
    New-Item -ItemType Directory -Path "data/person" -Force
    Move-Item "ConfLongDemo_JSI.txt" "data/person/"
    Write-Host "Person Activity Dataset downloaded" -ForegroundColor Green

    Write-Host ""
    Write-Host "All datasets downloaded successfully!" -ForegroundColor Green
    Write-Host "Check the 'data/' directory for all datasets." -ForegroundColor Green
    
    # List downloaded datasets
    Write-Host ""
    Write-Host "Downloaded datasets:" -ForegroundColor Yellow
    Get-ChildItem -Path "data" -Directory | ForEach-Object {
        Write-Host "  - $($_.Name)" -ForegroundColor White
    }
}
catch {
    Write-Host "Error occurred during download: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Please check your internet connection and try again." -ForegroundColor Red
}

Write-Host ""
Write-Host "Script completed. Press any key to exit..." -ForegroundColor Gray
Read-Host
