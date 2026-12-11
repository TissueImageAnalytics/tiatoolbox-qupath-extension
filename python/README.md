# qupath-tiatoolbox (Python sidecar)

QuPath installs this sidecar in its managed Python runtime. It exposes training
and inference through one Py4J `ClientServer`. The
[runtime template](../runtime/pyproject.toml) installs the published
[TIAToolbox 2.2.1 package](https://pypi.org/project/tiatoolbox/2.2.1/).

To upgrade an earlier runtime, install the updated JAR, restart QuPath
and choose **Extensions → TIAToolbox → Install Python runtime… → Re-install**
with the default source. To run the sidecar tests against this release, follow
the [test instructions](../README.md#tests).
