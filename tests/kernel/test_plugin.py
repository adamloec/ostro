from ostro.kernel import io, is_io


class Fetcher:
    @io
    async def fetch(self) -> str:
        return "page"

    def parse(self, page: str) -> str:
        return page.upper()


def test_a_method_marked_io_is_known_as_io_through_its_instance():
    fetcher = Fetcher()

    assert is_io(fetcher.fetch)
    assert not is_io(fetcher.parse)
