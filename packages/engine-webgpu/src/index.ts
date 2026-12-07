import {
  BodyPackManifestSchema,
  DfgManifestSchema,
  type BodyPackManifest,
  type DfgManifest,
  type FixtureMode,
} from "@drapeform/schema";

export interface DrapeformStudioSession {
  garment: DfgManifest;
  bodyPack: BodyPackManifest;
  activeMode: FixtureMode;
  backend: "webgpu" | "webgl2-fallback";
}

export function validateStudioInputs(
  rawGarment: unknown,
  rawBodyPack: unknown,
): { garment: DfgManifest; bodyPack: BodyPackManifest } {
  return {
    garment: DfgManifestSchema.parse(rawGarment),
    bodyPack: BodyPackManifestSchema.parse(rawBodyPack),
  };
}
