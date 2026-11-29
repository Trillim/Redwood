---
name: redwood-processing
description: Implement custom preprocessing and postprocessing callbacks for a model's named tensor inputs and outputs
---

# Redwood Processing

Some models have uncommon input and output processing to generate input tensors/convert output tensors into a consumable format. Such models might not run using the shipped preprocessing and postprocessing callbacks. In such situations, custom callbacks need to be supplied.

- Implement a Python function that takes in inputs and converts them into TensorInputs based on the model contract (preprocessing callback)
- Implement a Python function that takes in TensorOutputs and converts them into consumable output (postprocessing callback)
- Use the Redwood `Model` context manager object and pass in the defined callbacks (or shipped callbacks if usable)
- Run inference inside the context manager where user inputs can be passed in and consumable outputs can be displayed
