@echo off
rem B1 build: vc_reader + vc_object_store + vc_spiral from villa 0bddf2757 (C:\WindInf\b1\villa) into a venv on top of vcr.
rem Log: C:\WindInf\b1\build.log. Writes C:\WindInf\b1\build.done with the exit code.
setlocal
set LOG=C:\WindInf\b1\build.log
echo %date% %time% build start > %LOG%
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >> %LOG% 2>&1
set VCR=C:\Users\PC\miniconda3\envs\vcr
set DEPS=C:\WindInf\b1\deps
set CMAKE_PREFIX_PATH=%VCR%\Library;%DEPS%\Library
set PKG_CONFIG_PATH=%VCR%\Library\lib\pkgconfig;%DEPS%\Library\lib\pkgconfig
set PATH=%VCR%\Library\bin;%DEPS%\Library\bin;%PATH%
set CMAKE_GENERATOR=Ninja
set CMAKE_MAKE_PROGRAM=%VCR%\Library\bin\ninja.exe
set CMAKE_BUILD_PARALLEL_LEVEL=6
set CUDA_VISIBLE_DEVICES=-1
if not exist C:\WindInf\b1\venv\Scripts\python.exe (
  %VCR%\python.exe -m venv --system-site-packages C:\WindInf\b1\venv >> %LOG% 2>&1
)
set PY=C:\WindInf\b1\venv\Scripts\python.exe
rem DLL search path for the built modules (venv of a conda python does not add the base Library\bin itself)
> C:\WindInf\b1\venv\Lib\site-packages\b1_dlls.pth echo import os; [os.add_dll_directory(p) for p in (r'%VCR%\Library\bin', r'%DEPS%\Library\bin') if os.path.isdir(p)]
%PY% -m pip install -q "scikit-build-core>=0.10" >> %LOG% 2>&1 || goto fail
echo %time% vc_reader >> %LOG%
%PY% -m pip install -v --no-deps --no-build-isolation C:\WindInf\b1\villa\vc_reader -C cmake.define.VC_READER_ENABLE_CUDA=OFF >> %LOG% 2>&1 || goto fail
echo %time% vc_object_store >> %LOG%
%PY% -m pip install -v --no-deps --no-build-isolation C:\WindInf\b1\villa\vc_object_store -C cmake.define.VC_OBJECT_STORE_BUILD_SERVER=OFF -C cmake.define.VC_OBJECT_STORE_BUILD_TOOLS=OFF -C cmake.define.VC_OBJECT_STORE_BUILD_TESTS=OFF -C cmake.define.VC_READER_ENABLE_CUDA=OFF >> %LOG% 2>&1 || goto fail
echo %time% vc_spiral >> %LOG%
%PY% -m pip install -v --no-deps --no-build-isolation C:\WindInf\b1\villa\spiral-fitting >> %LOG% 2>&1 || goto fail
echo %time% smoke >> %LOG%
%PY% -c "import vc_reader, vc_object_store, torch; from vc_spiral import spiral_sampling, track_store; print('imports ok', torch.__version__, vc_object_store.__file__)" >> %LOG% 2>&1 || goto fail
echo 0 > C:\WindInf\b1\build.done
echo %date% %time% build OK >> %LOG%
exit /b 0
:fail
echo 1 > C:\WindInf\b1\build.done
echo %date% %time% build FAILED >> %LOG%
exit /b 1
