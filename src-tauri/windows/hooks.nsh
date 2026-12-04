; ONNX Runtime loads DirectML and its CUDA provider from the executable's folder. ort's build
; script links them into target/release, and makensis runs from target/release/nsis/<arch>, so
; they're two levels up. /nonfatal skips the CUDA files in builds without CUDA.
!macro NSIS_HOOK_POSTINSTALL
  SetOutPath "$INSTDIR"
  File /nonfatal "..\..\DirectML.dll"
  File /nonfatal "..\..\onnxruntime_providers_shared.dll"
  File /nonfatal "..\..\onnxruntime_providers_cuda.dll"
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  Delete "$INSTDIR\DirectML.dll"
  Delete "$INSTDIR\onnxruntime_providers_shared.dll"
  Delete "$INSTDIR\onnxruntime_providers_cuda.dll"
!macroend
