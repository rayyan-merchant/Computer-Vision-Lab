Here are the complete commands for installing, setting up, and using **CVAssist on Windows PowerShell**, in the correct order.

## **1. Check Python and pip**

```
python --version
python -m pip --version
```

## **2. Install CVAssist**

```
python -m pip install cvassist
```

## **3. Add CVAssist to PATH**

The following commands automatically detect the Python Scripts directory, so they should work regardless of your Python version.

```
$scriptPath = python -c "import sysconfig; print(sysconfig.get_path('scripts'))"

$env:Path += ";$scriptPath"

[Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";$scriptPath", "User")
```

## **4. Verify installation**

```
cvassist --help
```

## **5. Download and set up models**

```
cvassist setup
```

This is a one-time process. Make sure all four components show `OK`:

Answer re-ranker (ask)

OK

MCQ reader (mcq)

OK

Code model (code)

OK

Code runtime (llama.cpp)

OK

## **6. Start using CVAssist**

**For theoretical questions:**

```
cvassist ask "Explain histogram equalization"
```

**For code generation:**

```
cvassist code "Implement Canny edge detection using OpenCV"
```

**For multiple-choice questions:**

```
cvassist mcq "Which filter removes salt and pepper noise? A) Gaussian B) Median C) Sobel D) Laplacian"
```

## **Complete installation — single copy-paste block**

For anyone installing CVAssist from scratch with Python already installed:

```
python --version
python -m pip install cvassist

$scriptPath = python -c "import sysconfig; print(sysconfig.get_path('scripts'))"

$env:Path += ";$scriptPath"

[Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";$scriptPath", "User")

cvassist --help
cvassist setup

cvassist ask "Explain histogram equalization"

```

Once installed and configured, you only need these commands whenever you want to use CVAssist:

```
cvassist ask "Your question"
cvassist code "Your coding problem"
cvassist mcq "Your MCQ with options"
```

**For your current laptop, you can skip directly to Step 3**, since CVAssist and all its models are already installed.
