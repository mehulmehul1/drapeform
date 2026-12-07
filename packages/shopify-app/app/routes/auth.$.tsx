import type { LoaderFunctionArgs } from "react-router";
import { authenticate } from "../shopify.server.js";

export async function loader({ request }: LoaderFunctionArgs) {
  await authenticate.admin(request);
  return null;
}
