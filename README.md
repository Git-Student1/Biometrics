TODO: Access to recorded images / export function

# How to set up using Linux (Preferred  Ubuntu 22)

# About
This project was set up using nicknocknacks face verification (https://github.com/nicknochnack/FaceRecognition/tree/main) as a reference.

## Differences to @nicknocknack s version
- Program was changed from jupyter-notebook to regular python project to enable execution under windows wsl (more about it under ...)
- Versioning of saved models + option to load specific model
- Removal of unused checkpoints heavily reducing filled up storage during modeltraining.
- User interaction was added
  - Opiton tonn load model
  - option to either load existing images froma folder of the users choice or take new ones  
- Added identification (previouly only had verification)
- Added docker file for building a docker image
- Refactorings
  - removal of multiple code dublications for better maintainablility and extendability (like camera-user interaction: pos/anc image creation & image taking for verification)
  - moved constants to top of the file as field values so that they are ersier to find and modify
  - Upgraded the project from python3.7 to python 3.10-13 for maintainability
  - added workflow that allows the user to firetly load an existingmodel before prior training to remove unnessasary code execution and waiting time
  - added handling
    - when camera is not available
    - the usetr does invalid inputs during selection of models, or other interaction options
  - tried to use CTKFileDialog to improve user experience while selecting files compared to tk.filedialog, but as it required system/userspecific configuration files on host machine, which is not guaranteed to exist, I did not keep that change.
  -added requirements file
  - created custom requirements folder and requirements file structureto accomondate  
