import { Logo } from "../components/Logo";
import { Compass } from "lucide-react";
import { ButtonLink } from "../components/ui/button";
import { EmptyState } from "../components/ui/feedback";

export function NotFoundPage() {
  return (
    <>
    <div className="mb-4 flex justify-center"><Logo size="md" /></div>
    <EmptyState icon={Compass} title="Page not found" action={<ButtonLink to="/">Go to the home page</ButtonLink>}>
      That address does not match any page. Check the link, or start from the home page.
    </EmptyState>
    </>
  );
}
